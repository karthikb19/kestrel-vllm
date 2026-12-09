"""Torch custom ops for the served KDA layers, so `torch.compile` keeps them opaque.

- `spec_dec::kda_state_read(q, states, slots)` reads each request's state straight from the
  store by slot: our Triton kernel on CUDA (`kda_kernels`, imported lazily since it needs
  triton), `reference_state_read` elsewhere.
- `spec_dec::kda_draft(hidden, positions, states, slots, layer)` is a whole KDA layer's draft on
  flat (tokens, hidden) rows. vLLM compiles its drafter once for every token count; the block
  reshape inside would make inductor pin that count (see `kda_served.compile_draft`), so the
  drafter graph sees only this flat op.

Each op's fake (meta) implementation gives compile the output shape.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from kestrel_vllm.plugin.kda_served import (
    DraftFn,
    fused_block_attention,
    reference_state_read,
)

# Rows from which the low-rank up-projection uses our kernel (C = 1 and 4 blocks stay on cuBLAS).
UP_MIN_ROWS = 32
# Custom ops take tensors and scalars only, so a layer's draft is looked up by its KDA layer
# index, as vLLM's attention op looks its layer up by name.
_DRAFTS: dict[int, tuple[DraftFn, int]] = {}


def register_draft(layer: int, draft: DraftFn, block_size: int) -> None:
    """Serve KDA layer `layer`'s `spec_dec::kda_draft` calls with `draft`, `block_size` rows a
    request."""
    if block_size < 1:
        raise ValueError(f"block_size must be positive, got {block_size}")
    _DRAFTS[layer] = (draft, block_size)


def low_rank_tiles(weight: Tensor, block_n: int, block_k: int) -> bool:
    """Whether `weight` (N, K) is contiguous and tiles by (block_n, block_k) kernel blocks."""
    n, k = weight.shape
    return weight.is_contiguous() and n % block_n == 0 and k % block_k == 0


@torch.library.custom_op("spec_dec::kda_state_read", mutates_args=())
def kda_state_read(q: Tensor, states: Tensor, slots: Tensor) -> Tensor:
    """q (N, R, H, Dk), states (S, H, Dv, Dk), slots (N,) -> (N, R, H, Dv) in states' dtype."""
    if q.is_cuda:
        from kestrel_vllm.plugin.kda_kernels import state_read

        return state_read(q, states, slots)
    return reference_state_read(q, states, slots)


@kda_state_read.register_fake
def _kda_state_read_fake(q: Tensor, states: Tensor, slots: Tensor) -> Tensor:
    return q.new_empty(*q.shape[:-1], states.shape[2], dtype=states.dtype)


@torch.library.custom_op("spec_dec::kda_low_rank_up", mutates_args=())
def kda_low_rank_up(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """x (..., K) @ weight (N, K)^T (+ bias): our Triton kernel inside CUDA graph capture,
    torch (cuBLAS) otherwise.

    The kernel wins from about 8 requests (56 rows) up; below 32 rows, and eagerly, cuBLAS
    is as fast or faster (hill rounds 2 and 3). A weight that does not tile stays on torch.
    """
    rows = x.numel() // max(1, x.shape[-1])
    if x.is_cuda and rows >= UP_MIN_ROWS and torch.cuda.is_current_stream_capturing():
        from kestrel_vllm.plugin import kda_kernels

        if low_rank_tiles(weight, kda_kernels.UP_BLOCK_N, kda_kernels.UP_BLOCK_K):
            return kda_kernels.low_rank_up(x, weight, bias)
    if bias is None:
        return x @ weight.t()
    # One cuBLAS call with the bias in its epilogue, as inductor emits outside the op.
    return torch.addmm(bias, x.reshape(-1, x.shape[-1]), weight.t()).view(*x.shape[:-1], -1)


@kda_low_rank_up.register_fake
def _kda_low_rank_up_fake(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    return x.new_empty(*x.shape[:-1], weight.shape[0])


def served_state_read(q: Tensor, states: Tensor, slots: Tensor) -> Tensor:
    """The `StateRead` the served layer uses: the custom op."""
    return torch.ops.spec_dec.kda_state_read(q, states, slots)


@torch.library.custom_op("spec_dec::kda_draft", mutates_args=())
def kda_draft(
    hidden: Tensor, positions: Tensor, states: Tensor, slots: Tensor, layer: int
) -> Tensor:
    """hidden (T, d) and positions (T,) for T / g one-block requests, states (S, H, Dv, Dk),
    slots (>= T / g,) the request map -> (T, d). Each block's anchor is its first position."""
    if layer not in _DRAFTS:
        raise RuntimeError(f"KDA layer {layer} has no registered draft; allocate the runtime")
    draft, block_size = _DRAFTS[layer]
    tokens, width = hidden.shape
    if tokens % block_size:
        raise ValueError(f"{tokens} query tokens are not whole blocks of {block_size}")
    n = tokens // block_size
    if slots.shape[0] < n:
        raise ValueError(f"{n} blocks but only {slots.shape[0]} request slots")
    block = hidden.view(n, block_size, width)
    anchors = positions.view(n, block_size)[:, 0]
    return draft(block, anchors, states, slots[:n]).reshape(tokens, width)


@kda_draft.register_fake
def _kda_draft_fake(
    hidden: Tensor, positions: Tensor, states: Tensor, slots: Tensor, layer: int
) -> Tensor:
    return torch.empty_like(hidden, memory_format=torch.contiguous_format)


def served_draft(
    hidden: Tensor, positions: Tensor, states: Tensor, slots: Tensor, layer: int
) -> Tensor:
    """A KDA layer's draft as served: the custom op."""
    return torch.ops.spec_dec.kda_draft(hidden, positions, states, slots, layer)


def _reference_block_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    anchors: Tensor,
    inv_freq: Tensor,
    eps: float,
) -> Tensor:
    dims = (q.shape[-1],)
    qn = F.rms_norm(q, dims, q_norm, eps)
    kn = F.rms_norm(k, dims, k_norm, eps)
    g = q.shape[1]
    positions = anchors[:, None] + torch.arange(g, device=q.device)
    half = q.shape[-1] // 2
    angles = positions[..., None].float() * inv_freq
    cos, sin = angles.cos()[..., None, :], angles.sin()[..., None, :]
    qr = torch.cat(
        (qn[..., :half] * cos - qn[..., half:] * sin, qn[..., half:] * cos + qn[..., :half] * sin),
        dim=-1,
    ).to(q.dtype)
    kr = torch.cat(
        (kn[..., :half] * cos - kn[..., half:] * sin, kn[..., half:] * cos + kn[..., :half] * sin),
        dim=-1,
    ).to(k.dtype)
    return fused_block_attention(qr, kr, v)


@torch.library.custom_op("spec_dec::kda_block_attn", mutates_args=())
def kda_block_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    anchors: Tensor,
    inv_freq: Tensor,
    eps: float,
) -> Tensor:
    """Fused Q/K RMSNorm + half-split RoPE + GQA in-block attention -> (N, g, H, D)."""
    dim = q.shape[-1]
    if (
        q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and dim >= 32
        and (dim & (dim - 1)) == 0
    ):
        from kestrel_vllm.plugin.kda_kernels import block_attn_rope_norm

        return block_attn_rope_norm(q, k, v, q_norm, k_norm, anchors, inv_freq, eps)
    return _reference_block_attn(q, k, v, q_norm, k_norm, anchors, inv_freq, eps)


@kda_block_attn.register_fake
def _kda_block_attn_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    anchors: Tensor,
    inv_freq: Tensor,
    eps: float,
) -> Tensor:
    return torch.empty_like(q, memory_format=torch.contiguous_format)
