"""Fake-quantized FP8 weight-only (W8A16) drafter weights: what serving them in FP8 would do to τ.

A served drafter's decode step reads every weight once whatever the batch, so storing the big
matrices in FP8 would halve that traffic. This module measures the accuracy side only: at load it
rounds each chosen matrix to FP8 E4M3 with one fp32 scale per output row (no calibration data)
and writes the dequantized values back in place, so every kernel multiplies by exactly what an
FP8 weight would hold (up to one bf16 rounding of each scaled value, ~2^-9 against E4M3's ~2^-4).
Activations, the recurrent state and the scan stay as they are. Nothing gets faster.
See knowledge/research/2026-12-03-draft-fp8-weights.md.
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from kestrel_vllm.plugin.cells import DraftWeightFormat
from kestrel_vllm.plugin.kda_served import FusedKda
from kestrel_vllm.plugin.w8a16 import dequantize, quantize_rows


def fake_quant_rows_e4m3(weight: Tensor) -> Tensor:
    """A (out, in) weight rounded to `w8a16`'s format (E4M3, row scales), dequantized."""
    return dequantize(quantize_rows(weight), weight.dtype)


def kda_weights(fused: Sequence[FusedKda]) -> list[Tensor]:
    """Each KDA layer's fused projections: the block side, the context side and the output."""
    return [w for f in fused for w in (f.block_weight, f.context_weight, f.out_weight)]


def mlp_weights(mlps: Sequence[nn.Module]) -> list[Tensor]:
    """Every 2-D weight inside the given MLP modules (gate_up and down for Qwen2MLP)."""
    return [
        p for mlp in mlps for name, p in mlp.named_parameters() if p.dim() == 2 and "weight" in name
    ]


def chosen_weights(
    fmt: DraftWeightFormat, fused: Sequence[FusedKda], mlps: Sequence[nn.Module]
) -> list[Tensor]:
    """The weights `fmt` serves in FP8: none, the KDA projections, or those plus the MLPs."""
    if fmt == "bf16":
        return []
    if fmt == "fp8-kda":
        return kda_weights(fused)
    return [*kda_weights(fused), *mlp_weights(mlps)]


@torch.no_grad()
def quantize_draft_weights(
    fmt: DraftWeightFormat, fused: Sequence[FusedKda], mlps: Sequence[nn.Module]
) -> int:
    """Round the weights `fmt` chooses in place (views of them follow); returns how many."""
    weights = chosen_weights(fmt, fused, mlps)
    for weight in weights:
        weight.copy_(fake_quant_rows_e4m3(weight))
    return len(weights)
