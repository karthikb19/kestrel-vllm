"""FP8 weight-only (W8A16) weights: E4M3 values with one fp32 scale per output row.

The format the τ check fake-quantizes to (`draft_quant`) and the Triton kernel multiplies with
(`w8a16_triton`): y = (x @ fp8.T) * scale, x in bf16, accumulated in fp32. Every E4M3 value is
exact in bf16, so upcasting a weight tile loses nothing. Pure torch, so it runs on CPU.
"""

from typing import NamedTuple

import torch
from torch import Tensor

E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
# Keeps an all-zero row's scale positive, so it divides to zeros instead of NaNs.
MIN_SCALE = 1e-30


class Fp8Weight(NamedTuple):
    """An (out, in) weight as E4M3 `data` (out, in) and fp32 `scale` (out,)."""

    data: Tensor
    scale: Tensor


def quantize_rows(weight: Tensor) -> Fp8Weight:
    """`weight` (out, in) in E4M3, each row scaled so its largest magnitude maps to 448."""
    if weight.dim() != 2:
        raise ValueError(f"a weight must be (out, in), got shape {tuple(weight.shape)}")
    wide = weight.float()
    scale = (wide.abs().amax(dim=-1) / E4M3_MAX).clamp_min(MIN_SCALE)
    return Fp8Weight((wide / scale[:, None]).to(torch.float8_e4m3fn), scale)


def dequantize(weight: Fp8Weight, dtype: torch.dtype) -> Tensor:
    """The (out, in) values `weight` stands for, in `dtype`."""
    return (weight.data.float() * weight.scale[:, None]).to(dtype)


def w8a16_reference(x: Tensor, weight: Fp8Weight) -> Tensor:
    """x (M, in) @ weight.T as the kernel computes it: fp32 sums, row scale last, x's dtype."""
    if x.dim() != 2 or x.shape[1] != weight.data.shape[1]:
        raise ValueError(f"x {tuple(x.shape)} does not match weight {tuple(weight.data.shape)}")
    acc = x.float() @ weight.data.float().t()
    return (acc * weight.scale).to(x.dtype)


def check_matmul_inputs(x: Tensor, weight: Fp8Weight) -> None:
    """Raise unless bf16 x (M, K) and `weight` (E4M3 (N, K), fp32 (N,)) fit the kernel."""
    data, scale = weight
    if x.dtype != torch.bfloat16 or data.dtype != torch.float8_e4m3fn:
        raise ValueError(f"need bf16 x and e4m3 weights, got {x.dtype} and {data.dtype}")
    if x.dim() != 2 or data.dim() != 2 or x.shape[1] != data.shape[1]:
        raise ValueError(f"x {tuple(x.shape)} does not match weight {tuple(data.shape)}")
    # The kernel reads scales at unit stride.
    if scale.dtype != torch.float32 or scale.shape != (data.shape[0],) or not scale.is_contiguous():
        raise ValueError(f"need contiguous fp32 scales of shape ({data.shape[0]},)")
    if not x.device == data.device == scale.device:
        raise ValueError(f"x, data and scale on {x.device}, {data.device}, {scale.device}")
