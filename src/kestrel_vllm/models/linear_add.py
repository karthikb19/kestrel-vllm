"""Add-only linear memory (RAttention's): S_n = sum_{t<n} k_t v_t^T, no forget gate, no delta rule.

Tensors follow `gdn.py`: tokens are (B, T, H, D), states (B, H, Dk, Dv), and a prefix state of
length n has absorbed tokens 0..n-1. A read at anchor a is q^T S_a = sum_{t<a} (q . k_t) v_t,
plain causal linear attention, so a block's read is exactly linear in each write with weight
q . k_t. With RAttention's softmax feature map, k and q are already phi(x) when they get here
(`GDNContextMixer` applies it). See knowledge/research/long-range-copying.md section 3a.
"""

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint as recompute_in_backward


def add_step(state: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Absorb one token: S' = S + k v^T. state (B, H, Dk, Dv); k (B, H, Dk); v (B, H, Dv)."""
    return state + k[..., :, None] * v[..., None, :]


def prefix_states(k: Tensor, v: Tensor) -> Tensor:
    """Every prefix state, (B, H, T + 1, Dk, Dv): a test reference only, O(T) states."""
    batch, _, heads, dk = k.shape
    state = k.new_zeros(batch, heads, dk, v.shape[-1])
    states = [state]
    for t in range(k.shape[1]):
        state = add_step(state, k[:, t], v[:, t])
        states.append(state)
    return torch.stack(states, dim=2)


def final_state(state: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """State (B, H, Dk, Dv) after absorbing every token of k, v into `state`, in state's dtype."""
    if k.shape[1] == 0:
        return state
    work = torch.promote_types(state.dtype, torch.float32)
    added = torch.einsum("bthk,bthv->bhkv", k.to(work), v.to(work))
    return (state.to(work) + added).to(state.dtype)


def read_at_anchors_recurrent(q: Tensor, k: Tensor, v: Tensor, anchors: Tensor) -> Tensor:
    """q^T S_anchor by a token loop over the state, (B, M, g, Hq, Dv): the reference path.

    q is (B, M, g, Hq, Dk) with Hq a multiple of the state heads (GQA); anchors (B, M) in [0, T].
    """
    _check(q, k, anchors)
    batch, num_blocks, gamma, q_heads, dk = q.shape
    heads = k.shape[2]
    u = q.reshape(batch, num_blocks, gamma, heads, q_heads // heads, dk)
    state = k.new_zeros(batch, heads, dk, v.shape[-1])
    read = u.new_zeros(*u.shape[:-1], v.shape[-1])
    for t in range(k.shape[1] + 1):
        here = (anchors == t)[:, :, None, None, None, None]
        if bool(here.any()):
            read = torch.where(here, torch.einsum("bmghrk,bhkv->bmghrv", u, state), read)
        if t < k.shape[1]:
            state = add_step(state, k[:, t], v[:, t])
    return read.reshape(batch, num_blocks, gamma, q_heads, v.shape[-1])


def read_at_anchors(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    anchors: Tensor,
    chunk_size: int,
    *,
    checkpoint: bool = False,
) -> Tensor:
    """q^T S_anchor for every block query, (B, M, g, Hq, Dv), chunk by chunk.

    Keyframes are prefix states at chunk boundaries (a running sum of per-chunk k^T v); the
    r = a % C tokens after the keyframe are read like causal linear attention within the chunk.
    Shapes as `read_at_anchors_recurrent`. Computed in at least fp32, returned in v's dtype.
    """
    _check(q, k, anchors)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    args = (q, k, v, anchors, chunk_size)
    if checkpoint:
        return recompute_in_backward(_read_at_anchors, *args, use_reentrant=False)
    return _read_at_anchors(*args)


def windowed_read_at_anchors(
    q: Tensor, k: Tensor, v: Tensor, anchors: Tensor, window: int, chunk_size: int
) -> Tensor:
    """The read of a state holding only tokens max(a - window, 0)..a-1, (B, M, g, Hq, Dv).

    Add-only states are sums, so this is the anchor read minus the read at a - window.
    """
    if window < 0:
        raise ValueError(f"window must be >= 0, got {window}")
    start = (anchors - window).clamp(min=0)
    return read_at_anchors(q, k, v, anchors, chunk_size) - read_at_anchors(
        q, k, v, start, chunk_size
    )


def _read_at_anchors(q: Tensor, k: Tensor, v: Tensor, anchors: Tensor, chunk_size: int) -> Tensor:
    batch, length, heads, dk = k.shape
    dv = v.shape[-1]
    _, num_blocks, gamma, q_heads, _ = q.shape
    work = torch.promote_types(k.dtype, torch.float32)
    num_chunks = max(1, -(-length // chunk_size))
    pad = num_chunks * chunk_size - length
    kc, vc = (
        torch.cat(
            (x.to(work), x.new_zeros(batch, pad, heads, x.shape[-1], dtype=work)), dim=1
        ).view(batch, num_chunks, chunk_size, heads, x.shape[-1])
        for x in (k, v)
    )
    sums = torch.einsum("bnchk,bnchv->bnhkv", kc, vc)
    zero = sums.new_zeros(batch, 1, heads, dk, dv)
    keyframes = torch.cat((zero, sums.cumsum(1)), dim=1)
    chunk_idx = anchors // chunk_size
    offset = anchors - chunk_idx * chunk_size
    # An anchor exactly at the padded end replays r = 0 tokens, so the clamped chunk is masked.
    data_idx = chunk_idx.clamp(max=num_chunks - 1)
    batch_idx = torch.arange(batch, device=k.device)[:, None]
    u = q.to(work).reshape(batch, num_blocks, gamma, heads, q_heads // heads, dk)
    from_keyframe = torch.einsum("bmghrk,bmhkv->bmghrv", u, keyframes[batch_idx, chunk_idx])
    scores = torch.einsum("bmghrk,bmshk->bmghrs", u, kc[batch_idx, data_idx])
    replayed = torch.arange(chunk_size, device=k.device) < offset[..., None]
    scores = scores * replayed[:, :, None, None, None, :]
    read = from_keyframe + torch.einsum("bmghrs,bmshv->bmghrv", scores, vc[batch_idx, data_idx])
    return read.reshape(batch, num_blocks, gamma, q_heads, dv).to(v.dtype)


def _check(q: Tensor, k: Tensor, anchors: Tensor) -> None:
    length = k.shape[1]
    if anchors.numel() and (anchors.min() < 0 or anchors.max() > length):
        raise ValueError(f"anchors must lie in [0, {length}]")
    if q.shape[-2] % k.shape[2]:
        heads = (q.shape[-2], k.shape[2])
        raise ValueError(f"query heads {heads[0]} must be a multiple of state heads {heads[1]}")
