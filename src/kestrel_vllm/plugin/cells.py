"""What one throughput cell is: a context band, a concurrency, a decoder, its prompts.

Pure pydantic, so the pinned vLLM image imports it.
See knowledge/decisions/2026-11-21-throughput-bench.md (bands, grid) and
knowledge/decisions/2026-11-22-vllm-throughput-bench.md.
"""

from collections.abc import Mapping, Sequence
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

Band = Literal["short", "4-8k", "8-16k", "16-32k", "long-output"]
BANDS: tuple[Band, ...] = ("short", "4-8k", "8-16k", "16-32k", "long-output")
# The decoder name of the target served alone; every other decoder is a drafter's label.
TARGET_DECODER = "target"
# Drafter weights served as FP8 weight-only (fake-quantized by `draft_quant`, for τ only).
DraftWeightFormat = Literal["bf16", "fp8-kda", "fp8-kda-mlp"]
DRAFT_WEIGHTS_ENV = "SPEC_DEC_DRAFT_WEIGHTS"
WEIGHT_FORMATS: tuple[DraftWeightFormat, ...] = get_args(DraftWeightFormat)
# The server log line that proves the format took effect; the bench checks for it.
DRAFT_WEIGHTS_LOG = "KDA drafter weights served as "
# Each cell runs max(MIN_PROMPTS, PROMPTS_PER_SLOT * C) prompts, so every slot serves several.
MIN_PROMPTS = 16
PROMPTS_PER_SLOT = 3


def prompts_for(concurrency: int) -> int:
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    return max(MIN_PROMPTS, PROMPTS_PER_SLOT * concurrency)


class DrafterRun(BaseModel):
    """One drafter to serve: its decoder label and its `<variant>/<run>` export under r1/."""

    model_config = ConfigDict(frozen=True)

    label: str = Field(pattern=r"^[A-Za-z0-9_+-][A-Za-z0-9_.+-]*$")
    run: str = Field(pattern=r"^[^/\s.][^/\s]*/[^/\s.][^/\s]*$")
    draft_weights: DraftWeightFormat = "bf16"

    @field_validator("label")
    @classmethod
    def _not_target(cls, label: str) -> str:
        if label == TARGET_DECODER:
            raise ValueError(f"{TARGET_DECODER!r} names the target served alone, not a drafter")
        return label


class ThroughputCell(BaseModel):
    model_config = ConfigDict(frozen=True)

    band: Band
    concurrency: int = Field(ge=1)
    # "target" or a drafter's label (cells before 2026-12-02: "target", "A", "kda-nope").
    decoder: str = Field(min_length=1)
    n_prompts: int = Field(ge=1)
    # The largest reply cap among the cell's prompts; each request decodes to its own prompt's cap.
    max_new_tokens: int = Field(default=1024, ge=1)
    repeat: int = Field(default=0, ge=0)


class ThroughputPrompt(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    band: Band
    ids: tuple[int, ...] = Field(min_length=1)
    # The bench/v1 benchmark, or the long-tau-v3 slice (":<source>" for long documents).
    regime: str = Field(min_length=1)
    # The prompt's own reply cap, as its real τ set decodes it.
    max_new_tokens: int = Field(gt=0)


class PoolFile(BaseModel):
    """A band's prompts as our evaluator encodes them, with its stop ids, for the vLLM image."""

    model_config = ConfigDict(frozen=True)

    band: Band
    # The real τ prompt set the band's prompts and stop ids come from.
    prompt_set: str
    target: str
    target_revision: str
    stop_token_ids: tuple[int, ...]
    prompts: tuple[ThroughputPrompt, ...]


def check_pools(
    grid: Mapping[Band, Sequence[int]], pools: Mapping[Band, Sequence[ThroughputPrompt]]
) -> None:
    """Fail before any GPU work when a band's pool is missing or too small for its largest cell."""
    for band in BANDS:
        if band not in grid:
            continue
        need = prompts_for(max(grid[band]))
        have = len(pools.get(band, ()))
        if have < need:
            raise ValueError(f"band {band!r} has {have} prompts but a cell needs {need}")


def parse_draft_weights(text: str | None) -> DraftWeightFormat:
    """A weight format from text (DRAFT_WEIGHTS_ENV, a CLI flag); None or empty is "bf16"."""
    if not text:
        return "bf16"
    for choice in WEIGHT_FORMATS:
        if text == choice:
            return choice
    raise ValueError(f"unknown drafter weight format {text!r}; use one of {WEIGHT_FORMATS}")
