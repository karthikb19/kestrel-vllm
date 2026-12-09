"""Gated DeltaNet recurrence and keyframe anchor states, in pure PyTorch.

Tensors follow flash-linear-attention: tokens are (B, T, H, D) and states are (B, H, Dk, Dv).
A prefix state of length n has absorbed context tokens 0..n-1, so prefix 0 is the zero state.

The log-decay g is per head, (B, T, H), for GDN, or per key channel, (B, T, H, Dk), for Kimi Delta
Attention (KDA): every function here takes either, telling them apart by g's rank against k's.
See knowledge/research/kda-vs-gdn.md.
"""

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint as recompute_in_backward


def per_channel(g: Tensor, k: Tensor) -> bool:
    """True when g carries one log-decay per key channel (KDA), False for one per head (GDN)."""
    if g.dim() == k.dim():
        return True
    if g.dim() == k.dim() - 1:
        return False
    raise ValueError(
        f"g has {g.dim()} dims; k has {k.dim()}, so g needs {k.dim() - 1} or {k.dim()}"
    )


def key_decay(g: Tensor, k: Tensor) -> Tensor:
    """exp(g) shaped to scale a state's key rows: (..., Dk, 1) per channel, (..., 1, 1) per head."""
    return g.exp()[..., None] if per_channel(g, k) else g.exp()[..., None, None]


def gdn_step(state: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> Tensor:
    """Absorb one token: S' = (I - b k k^T) Diag(a) S + b k v^T with a = exp(g).

    Shapes: state (B, H, Dk, Dv); k (B, H, Dk); v (B, H, Dv); beta (B, H); g (B, H) per head
    (GDN, where Diag(a) is the scalar a) or (B, H, Dk) per key channel (KDA).
    """
    # As fla's naive_recurrent_gated_delta_rule and naive_recurrent_kda (fla/ops/*/naive.py).
    decayed = state * key_decay(g, k)
    predicted = torch.einsum("bhk,bhkv->bhv", k, decayed)
    delta = (v - predicted) * beta[..., None]
    return decayed + k[..., :, None] * delta[..., None, :]


def gdn_recurrent(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Token-by-token reference. Returns outputs (B, T, H, Dv) and the final state (B, H, Dk, Dv).

    Output t reads the state after absorbing token t, scaled by 1/sqrt(Dk), as in fla.
    """
    batch, length, heads, dk = k.shape
    state = _zero_state(k, v) if initial_state is None else initial_state
    scale = dk**-0.5
    outputs = []
    for t in range(length):
        state = gdn_step(state, k[:, t], v[:, t], g[:, t], beta[:, t])
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t] * scale, state))
    if not outputs:
        return v.new_zeros(batch, 0, heads, v.shape[-1]), state
    return torch.stack(outputs, dim=1), state


def gdn_prefix_states(k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> Tensor:
    """Every prefix state, (B, H, T + 1, Dk, Dv). Index n is the state after tokens 0..n-1.

    O(T) memory in states: a test reference only, never used for training.
    """
    state = _zero_state(k, v)
    states = [state]
    for t in range(k.shape[1]):
        state = gdn_step(state, k[:, t], v[:, t], g[:, t], beta[:, t])
        states.append(state)
    return torch.stack(states, dim=2)


def gdn_chunk_states(
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk_size: int,
    *,
    checkpoint: bool = False,
    initial_state: Tensor | None = None,
) -> Tensor:
    """Keyframe states at every chunk boundary, (B, H, T // chunk_size + 1, Dk, Dv).

    Keyframe i is the prefix state of length i * chunk_size. With checkpoint=True, autograd keeps
    only the keyframes and recomputes each chunk's token steps in backward. `initial_state`
    (B, H, Dk, Dv) is the state before token 0 (zero when None), so every keyframe builds on it.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    state = _zero_state(k, v) if initial_state is None else initial_state.to(k.dtype)
    keyframes = [state]
    for start in range(0, k.shape[1] - chunk_size + 1, chunk_size):
        chunk = (x[:, start : start + chunk_size] for x in (k, v, g, beta))
        if checkpoint:
            state = recompute_in_backward(_scan, state, *chunk, use_reentrant=False)
        else:
            state = _scan(state, *chunk)
        keyframes.append(state)
    return torch.stack(keyframes, dim=2)


def _scan(state: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> Tensor:
    for t in range(k.shape[1]):
        state = gdn_step(state, k[:, t], v[:, t], g[:, t], beta[:, t])
    return state


def states_at_anchors(
    keyframes: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    chunk_size: int,
) -> Tensor:
    """Prefix state of length `anchor` for every anchor, (B, M, H, Dk, Dv).

    A block at anchor a reads context tokens 0..a-1 (DeepSpec's mask is kv_idx < anchor), so it
    needs the prefix state of length a: keyframe a // chunk_size, then a % chunk_size replayed
    tokens (at most chunk_size - 1).
    """
    length = k.shape[1]
    if anchors.min() < 0 or anchors.max() > length:
        raise ValueError(f"anchors must lie in [0, {length}]")
    batch, heads = k.shape[0], k.shape[2]
    num_anchors = anchors.shape[1]
    keyframe_idx = anchors // chunk_size
    starts = keyframe_idx * chunk_size
    gather_kf = keyframe_idx[:, None, :, None, None].expand(-1, heads, -1, *keyframes.shape[-2:])
    state = keyframes.gather(2, gather_kf).transpose(1, 2)
    flat_state = state.reshape(batch * num_anchors, heads, *keyframes.shape[-2:])
    for offset in range(chunk_size - 1):
        positions = starts + offset
        active = (positions < anchors).reshape(-1)
        if not active.any():
            break
        # Clamp keeps the gather in range; inactive anchors discard the result below.
        safe = positions.clamp(max=length - 1)
        k_t, v_t, g_t, b_t = (_gather_tokens(x, safe) for x in (k, v, g, beta))
        stepped = gdn_step(flat_state, k_t, v_t, g_t, b_t)
        flat_state = torch.where(active[:, None, None, None], stepped, flat_state)
    return flat_state.reshape(batch, num_anchors, heads, *keyframes.shape[-2:])


def read_at_anchors(
    q: Tensor,
    keyframes: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    chunk_size: int,
    *,
    checkpoint: bool = False,
) -> Tensor:
    """q^T S_anchor for every block query without building one state per anchor, (B, M, g, Hq, Dv).

    q is (B, M, g, Hq, Dk) with Hq a multiple of the state heads (GQA). Each replayed update
    S' = a (I - b k k^T) S + b k v^T is pulled onto the query instead:
    q^T S' = (a (q - b (q.k) k))^T S + b (q.k) v^T, applied from the last replayed token back to
    the keyframe. Autograd then keeps query-sized vectors per step, not Dk x Dv matrices, and with
    checkpoint=True it keeps only the inputs and recomputes the replay in backward. A per-channel
    decay (KDA) pulls through the same way: q^T S' = (a * (q - b (q.k) k))^T S + b (q.k) v^T.
    """
    length = k.shape[1]
    if anchors.min() < 0 or anchors.max() > length:
        raise ValueError(f"anchors must lie in [0, {length}]")
    batch, num_blocks, gamma, q_heads, _ = q.shape
    kv_heads = k.shape[2]
    if q_heads % kv_heads:
        raise ValueError(f"query heads {q_heads} must be a multiple of state heads {kv_heads}")
    groups = q_heads // kv_heads
    u = q.reshape(batch, num_blocks, gamma, kv_heads, groups, q.shape[-1])
    keyframe_idx = anchors // chunk_size
    replay = (u, k, v, g, beta, anchors, keyframe_idx * chunk_size, chunk_size)
    if checkpoint:
        u, w = recompute_in_backward(_replay_onto_query, *replay, use_reentrant=False)
    else:
        u, w = _replay_onto_query(*replay)
    batch_idx = torch.arange(batch, device=k.device)[:, None]
    start_states = keyframes.transpose(1, 2)[batch_idx, keyframe_idx]
    read = torch.einsum("bmghrk,bmhkv->bmghrv", u, start_states) + w
    return read.reshape(batch, num_blocks, gamma, q_heads, v.shape[-1])


def read_window_at_anchors(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    window: int,
) -> Tensor:
    """q^T S for a state that absorbed only tokens max(a - window, 0)..a-1, (B, M, g, Hq, Dv).

    The receptive-field restriction of the why-D-fails probe (1c): the state is rebuilt exactly
    from the zero state at a - window, by pulling those tokens onto the query as `read_at_anchors`
    does. window 0 reads nothing; a window >= anchor is the unrestricted read. O(window) steps.
    """
    if window < 0:
        raise ValueError(f"window must be >= 0, got {window}")
    length = k.shape[1]
    if anchors.min() < 0 or anchors.max() > length:
        raise ValueError(f"anchors must lie in [0, {length}]")
    batch, num_blocks, gamma, q_heads, _ = q.shape
    kv_heads = k.shape[2]
    if q_heads % kv_heads:
        raise ValueError(f"query heads {q_heads} must be a multiple of state heads {kv_heads}")
    u = q.reshape(batch, num_blocks, gamma, kv_heads, q_heads // kv_heads, q.shape[-1])
    starts = (anchors - window).clamp(min=0)
    _, read = _replay_onto_query(u, k, v, g, beta, anchors, starts, window + 1)
    return read.reshape(batch, num_blocks, gamma, q_heads, v.shape[-1])


def _replay_onto_query(
    u: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    starts: Tensor,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Pull the tokens starts..anchors-1 onto u, last token first. Returns (u, w)."""
    w = u.new_zeros(*u.shape[:-1], v.shape[-1])
    for offset in reversed(range(chunk_size - 1)):
        positions = starts + offset
        active = (positions < anchors)[:, :, None, None, None, None]
        if not active.any():
            continue
        # Clamp keeps the gather in range; inactive anchors keep their u and w below.
        safe = positions.clamp(max=k.shape[1] - 1)
        k_t, v_t, g_t, b_t = (_gather_per_block(x, safe) for x in (k, v, g, beta))
        b_t = b_t[..., None, None]
        # Per channel, a_t (B, M, H, 1, Dk) scales each query channel; per head, the whole query.
        a_t = g_t.exp()[..., None, :] if per_channel(g_t, k_t) else g_t.exp()[..., None, None]
        proj = (u * k_t[..., None, :]).sum(-1, keepdim=True)
        w = torch.where(active, w + b_t * proj * v_t[..., None, :], w)
        u = torch.where(active, a_t * (u - b_t * proj * k_t[..., None, :]), u)
    return u, w


def _gather_per_block(x: Tensor, positions: Tensor) -> Tensor:
    """Pick x[b, positions[b, m]] as (B, M, 1, ...) so it broadcasts over the block's queries."""
    batch_idx = torch.arange(x.shape[0], device=x.device)[:, None].expand_as(positions)
    return x[batch_idx, positions][:, :, None]


def _gather_tokens(x: Tensor, positions: Tensor) -> Tensor:
    """Pick x[b, positions[b, m]] for every (b, m), flattened to (B * M, ...)."""
    batch_idx = torch.arange(x.shape[0], device=x.device)[:, None].expand_as(positions)
    return x[batch_idx, positions].reshape(-1, *x.shape[2:])


def _zero_state(k: Tensor, v: Tensor) -> Tensor:
    batch, _, heads, dk = k.shape
    return k.new_zeros(batch, heads, dk, v.shape[-1])
