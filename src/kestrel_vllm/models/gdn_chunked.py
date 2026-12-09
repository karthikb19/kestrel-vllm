"""Chunkwise (WY / UT-transform) Gated DeltaNet: the fast path for keyframes and anchor reads.

Same tensors and results as the token loops in `gdn.py`, which stay as the reference. Inside a
chunk every token's corrected value u_t = beta_t (v_t - k_t^T a_t S_{t-1}) is found at once with
one unit-lower-triangular solve, so the only Python loop left runs once per chunk, not per token.
See knowledge/research/gdn-chunked-scan.md for the derivation.

g is per head (B, T, H) for GDN or per key channel (B, T, H, Dk) for KDA (`gdn.per_channel`). Per
channel, every decay weight exp(G_t - G_s) moves inside the key dot products, so the in-chunk Gram
matrix costs C x C x Dk per head instead of C x C: fine for CPU tests, while GPUs run fla's kernel.
See knowledge/research/kda-vs-gdn.md.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as recompute_in_backward

from kestrel_vllm.models.gdn import per_channel


class ChunkScan(NamedTuple):
    """One pass over the context, padded with no-op tokens to whole chunks.

    keyframes (B, H, N + 1, Dk, Dv): state after i whole chunks. keys (B, N, C, H, Dk) and
    values (B, N, C, H, Dv) are each chunk's keys and corrected values u. log_decay (B, N, C, H),
    or (B, N, C, H, Dk) per channel, is the within-chunk inclusive cumulative sum of g, kept in at
    least float32.
    """

    keyframes: Tensor
    keys: Tensor
    values: Tensor
    log_decay: Tensor


def chunk_scan(
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk_size: int,
    initial_state: Tensor | None = None,
) -> ChunkScan:
    """Run the delta rule chunk by chunk. Tokens are (B, T, H, D); beta is (B, T, H).

    g is (B, T, H) per head or (B, T, H, Dk) per key channel.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    batch, length, heads, dk = k.shape
    dv = v.shape[-1]
    num_chunks = max(1, -(-length // chunk_size))
    pad = num_chunks * chunk_size - length
    # Solve in at least float32: the triangular solve is the numerically delicate step.
    work = torch.promote_types(k.dtype, torch.float32)
    # A token with k = v = g = beta = 0 leaves the state unchanged, so padding is exact.
    kc, vc = (
        _pad_tokens(x.to(work), pad).view(batch, num_chunks, chunk_size, heads, -1) for x in (k, v)
    )
    channels = per_channel(g, k)
    gc, bc = (
        _pad_tokens(x.to(work), pad).view(batch, num_chunks, chunk_size, *x.shape[2:])
        for x in (g, beta)
    )
    gamma = gc.cumsum(2)
    # (B, N, C, H, 1) per head or (B, N, C, H, Dk) per channel: broadcasts against the keys.
    gamma_k = gamma if channels else gamma[..., None]

    strict = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=k.device).tril(-1)
    if channels:
        decay = _masked_exp(gamma[:, :, :, None] - gamma[:, :, None, :], strict[..., None, None])
        gram = torch.einsum("bnthk,bnshk,bntshk->bntsh", kc, kc, decay)
        coupling = (bc[:, :, :, None] * gram).permute(0, 1, 4, 2, 3)
    else:
        decay = _masked_exp(gamma[:, :, :, None] - gamma[:, :, None, :], strict[..., None])
        gram = torch.einsum("bnthk,bnshk->bntsh", kc, kc)
        coupling = (bc[:, :, :, None] * decay * gram).permute(0, 1, 4, 2, 3)
    rhs = torch.cat((bc[..., None] * vc, (bc[..., None] * gamma_k.exp()) * kc), dim=-1)
    # unitriangular=True reads only the strict lower part, i.e. it solves (I + coupling) x = rhs.
    solved = torch.linalg.solve_triangular(
        coupling, rhs.permute(0, 1, 3, 2, 4), upper=False, unitriangular=True
    )
    u_free, u_from_state = solved.split((dv, dk), dim=-1)
    to_end = (gamma_k[:, :, -1:] - gamma_k).exp()
    keys_to_end = (to_end * kc).permute(0, 1, 3, 4, 2)
    chunk_decay = gamma_k[:, :, -1].exp()[..., None]

    state = (
        k.new_zeros(batch, heads, dk, dv, dtype=work)
        if initial_state is None
        else initial_state.to(work)
    )
    keyframes, values = [state], []
    for i in range(num_chunks):
        u = u_free[:, i] - u_from_state[:, i] @ state
        state = chunk_decay[:, i] * state + keys_to_end[:, i] @ u
        keyframes.append(state)
        values.append(u)
    return ChunkScan(
        keyframes=torch.stack(keyframes, dim=2).to(k.dtype),
        keys=kc.to(k.dtype),
        values=torch.stack(values, dim=1).transpose(2, 3).to(k.dtype),
        # bf16 steps 0.25 near -32, so differences of a bf16 cumsum ruin decay gradients.
        log_decay=gamma,
    )


def chunk_states(k: Tensor, v: Tensor, g: Tensor, beta: Tensor, chunk_size: int) -> Tensor:
    """Keyframes at chunk boundaries, (B, H, T // chunk_size + 1, Dk, Dv), as gdn_chunk_states."""
    keyframes = chunk_scan(k, v, g, beta, chunk_size).keyframes
    return keyframes[:, :, : k.shape[1] // chunk_size + 1]


def final_state(
    state: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, chunk_size: int
) -> Tensor:
    """State (B, H, Dk, Dv) after absorbing every token of k, v, g, beta into `state`."""
    # Chunk boundaries do not change the final state, so short commits skip padding a full chunk.
    chunk = max(1, min(chunk_size, k.shape[1]))
    return chunk_scan(k, v, g, beta, chunk, initial_state=state).keyframes[:, :, -1]


class _AnchorChunks(NamedTuple):
    """Per-anchor slice of a ChunkScan: start state, the chunk's keys/values, and decay weights.

    start_decay (B, M, H) and token_decay (B, M, C, H) gain a trailing Dk axis per channel.
    """

    start: Tensor
    keys: Tensor
    values: Tensor
    start_decay: Tensor
    token_decay: Tensor


def _anchor_chunks(scan: ChunkScan, anchors: Tensor, chunk_size: int) -> _AnchorChunks:
    """Prefix state of length a = keyframe a // C plus the first r = a % C tokens of that chunk."""
    num_chunks = scan.keys.shape[1]
    chunk_idx = anchors // chunk_size
    offset = anchors - chunk_idx * chunk_size
    # An anchor exactly at the padded end has r = 0, so the clamped chunk's tokens are all masked.
    data_idx = chunk_idx.clamp(max=num_chunks - 1)
    batch_idx = torch.arange(anchors.shape[0], device=anchors.device)[:, None]
    start = scan.keyframes.transpose(1, 2)[batch_idx, chunk_idx]
    gamma = scan.log_decay[batch_idx, data_idx]
    # Per head, a unit channel axis lets one code path serve both decay shapes.
    channels = gamma.dim() == scan.keys.dim()
    gamma_k = gamma if channels else gamma[..., None]
    # Decay after r tokens is the inclusive cumsum at r - 1, or 0 for r = 0.
    before = F.pad(gamma_k, (0, 0, 0, 0, 1, 0))
    log_start = before.gather(
        2, offset[:, :, None, None, None].expand(-1, -1, 1, *gamma_k.shape[-2:])
    )
    positions = torch.arange(chunk_size, device=anchors.device)
    replayed = (positions < offset[..., None])[..., None, None]
    start_decay, token_decay = log_start[:, :, 0].exp(), _masked_exp(log_start - gamma_k, replayed)
    if not channels:
        start_decay, token_decay = start_decay[..., 0], token_decay[..., 0]
    return _AnchorChunks(
        start=start,
        keys=scan.keys[batch_idx, data_idx],
        values=scan.values[batch_idx, data_idx],
        start_decay=start_decay.to(scan.keys.dtype),
        token_decay=token_decay.to(scan.keys.dtype),
    )


def states_at_anchors(
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    chunk_size: int,
    *,
    checkpoint: bool = False,
    initial_state: Tensor | None = None,
) -> Tensor:
    """Prefix state of length `anchor` for every anchor, (B, M, H, Dk, Dv).

    `initial_state` (B, H, Dk, Dv) is the state before token 0 (zero when None).
    """
    _check_anchors(anchors, k.shape[1])
    args = (k, v, g, beta, anchors, chunk_size, initial_state)
    if checkpoint:
        return recompute_in_backward(_states_at_anchors, *args, use_reentrant=False)
    return _states_at_anchors(*args)


def _states_at_anchors(
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    chunk_size: int,
    initial_state: Tensor | None = None,
) -> Tensor:
    scan = chunk_scan(k, v, g, beta, chunk_size, initial_state=initial_state)
    parts = _anchor_chunks(scan, anchors, chunk_size)
    if parts.token_decay.dim() == parts.keys.dim():
        keys = parts.token_decay * parts.keys
        replayed = torch.einsum("bmshk,bmshv->bmhkv", keys, parts.values)
        return parts.start_decay[..., None] * parts.start + replayed
    replayed = torch.einsum("bmsh,bmshk,bmshv->bmhkv", parts.token_decay, parts.keys, parts.values)
    return parts.start_decay[..., None, None] * parts.start + replayed


def read_at_anchors(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    chunk_size: int,
    *,
    checkpoint: bool = False,
    initial_state: Tensor | None = None,
) -> Tensor:
    """q^T S_anchor for every block query, (B, M, g, Hq, Dv); q is (B, M, g, Hq, Dk), GQA.

    The r replayed tokens are read like causal linear attention over the chunk's corrected
    values, q^T S = e^{L_r} q^T S_kf + sum_{s<r} e^{L_r - G_s} (q.k_s) u_s, so no per-anchor
    state is built beyond the gathered keyframe. checkpoint=True keeps only the inputs and
    recomputes the scan and the read in backward. `initial_state` (B, H, Dk, Dv) is the state
    before token 0 (zero when None).
    """
    _check_anchors(anchors, k.shape[1])
    q_heads, kv_heads = q.shape[-2], k.shape[2]
    if q_heads % kv_heads:
        raise ValueError(f"query heads {q_heads} must be a multiple of state heads {kv_heads}")
    args = (q, k, v, g, beta, anchors, chunk_size, initial_state)
    if checkpoint:
        return recompute_in_backward(_read_at_anchors, *args, use_reentrant=False)
    return _read_at_anchors(*args)


def _read_at_anchors(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    chunk_size: int,
    initial_state: Tensor | None = None,
) -> Tensor:
    batch, num_blocks, gamma, q_heads, dk = q.shape
    kv_heads = k.shape[2]
    u = q.reshape(batch, num_blocks, gamma, kv_heads, q_heads // kv_heads, dk)
    scan = chunk_scan(k, v, g, beta, chunk_size, initial_state=initial_state)
    parts = _anchor_chunks(scan, anchors, chunk_size)
    if parts.token_decay.dim() == parts.keys.dim():
        # Per channel the decays weight query channels, so they go in before the dot products.
        start_u = u * parts.start_decay[:, :, None, :, None, :]
        from_keyframe = torch.einsum("bmghrk,bmhkv->bmghrv", start_u, parts.start)
        keys = parts.token_decay * parts.keys
        scores = torch.einsum("bmghrk,bmshk->bmghrs", u, keys)
    else:
        from_keyframe = torch.einsum("bmghrk,bmhkv->bmghrv", u, parts.start)
        from_keyframe = parts.start_decay[:, :, None, :, None, None] * from_keyframe
        scores = torch.einsum("bmghrk,bmshk->bmghrs", u, parts.keys)
        scores = scores * parts.token_decay.permute(0, 1, 3, 2)[:, :, None, :, None, :]
    read = from_keyframe + torch.einsum("bmghrs,bmshv->bmghrv", scores, parts.values)
    return read.reshape(batch, num_blocks, gamma, q_heads, v.shape[-1])


def _check_anchors(anchors: Tensor, length: int) -> None:
    if anchors.min() < 0 or anchors.max() > length:
        raise ValueError(f"anchors must lie in [0, {length}]")


def _masked_exp(log_weight: Tensor, keep: Tensor) -> Tensor:
    # Masking before exp keeps exp off positive exponents, which could overflow to inf.
    return torch.where(keep, log_weight, float("-inf")).exp()


def _pad_tokens(x: Tensor, pad: int) -> Tensor:
    """Append `pad` zero tokens along dim 1."""
    if not pad:
        return x
    return torch.cat((x, x.new_zeros(x.shape[0], pad, *x.shape[2:])), dim=1)
