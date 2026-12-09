"""The vLLM τ check's inputs and verdict: does A in vLLM accept what it accepts in our evaluator?

vLLM counts drafts (verification steps per request) and accepted draft tokens; pooled per
benchmark, τ = 1 + accepted / drafts, the bonus included, as `bench_tau` pools tokens per pass.
Pure pydantic, so the pinned vLLM image can import it.

vLLM counts `num_accepted = len(generated) - 1` per pass before stop / max_tokens truncation, while
`bench_tau` cuts a pass at a drafted stop token with no bonus; at most one pass per prompt differs,
so vLLM's τ reads slightly high.
"""

import hashlib
from collections.abc import Callable, Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from kestrel_vllm.data.benchmarks import BenchmarkName
from kestrel_vllm.plugin.cells import DraftWeightFormat

DRAFTS_METRIC = "vllm:spec_decode_num_drafts"
ACCEPTED_METRIC = "vllm:spec_decode_num_accepted_tokens"


def output_sha256(generated: Sequence[int]) -> str:
    """Same hash as `bench_tau.output_sha256`, so outputs compare across the two evaluators."""
    return hashlib.sha256(",".join(map(str, generated)).encode()).hexdigest()


class EncodedPrompt(BaseModel):
    """A bench prompt encoded by our evaluator's own chat template (thinking off)."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    benchmark: BenchmarkName
    ids: tuple[int, ...] = Field(min_length=1)


class PromptSet(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: str
    target: str
    target_revision: str
    stop_token_ids: tuple[int, ...]
    prompts: tuple[EncodedPrompt, ...]

    def benchmarks(self) -> list[BenchmarkName]:
        return list(dict.fromkeys(p.benchmark for p in self.prompts))


class BenchmarkCounts(BaseModel):
    """One benchmark's vLLM run: counter deltas and output hashes."""

    model_config = ConfigDict(frozen=True)

    benchmark: BenchmarkName
    prompts: int = Field(ge=0)
    drafts: int = Field(ge=0)
    accepted: int = Field(ge=0)
    output_sha256: dict[str, str]

    @computed_field
    @property
    # Slightly high versus bench_tau at stop tokens (see the module docstring).
    def tau(self) -> float | None:
        return 1 + self.accepted / self.drafts if self.drafts else None


class ReferenceResult(BaseModel):
    """The fields of a `bench_tau` per-prompt result the comparison reads."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    prompt_id: str
    benchmark: BenchmarkName
    tokens_per_pass: tuple[int, ...]
    output_sha256: str


class ReferenceReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    complete: bool
    checkpoint_sha256: str
    block_size: int
    stop_token_ids: tuple[int, ...]
    results: tuple[ReferenceResult, ...]


class ExportSummary(BaseModel):
    """The fields of `convert.ExportReport` the τ job reads, without importing torch-side code."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    checkpoint_sha256: str
    block_size: int
    # Picks vLLM's speculative method (names.method_for); older exports are the built-in class.
    architecture: str = "Qwen3DSparkModel"


class BenchmarkVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    benchmark: BenchmarkName
    vllm_tau: float | None
    reference_tau: float | None
    # Prompts in both runs whose outputs differ (bf16 near-ties flip argmaxes; many means a bug).
    divergent: int
    compared: int


class TauComparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    benchmarks: tuple[BenchmarkVerdict, ...]
    vllm_overall: float | None
    reference_overall: float | None


class TauCheckReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    vllm: str
    run: str
    counts: tuple[BenchmarkCounts, ...]
    comparison: TauComparison


class NamedMetric(Protocol):
    """The part of a vLLM metrics snapshot entry the counter sum reads."""

    name: str


def counter(metrics: Sequence[NamedMetric], name: str) -> int:
    """Sum of a vLLM counter over its label sets (one per engine)."""
    return int(sum(getattr(m, "value", 0) for m in metrics if m.name == name))


def reference_tau(results: Sequence[ReferenceResult]) -> float | None:
    """Pooled tokens per pass, as `bench_tau.benchmark_tau` computes it."""
    passes = [t for r in results for t in r.tokens_per_pass]
    return sum(passes) / len(passes) if passes else None


def _macro(values: Sequence[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def check_lengths(prompt_set: PromptSet, max_new_tokens: int, max_model_len: int) -> None:
    """Raises ValueError if the longest prompt plus its reply cannot fit the engine's context."""
    longest = max(len(p.ids) for p in prompt_set.prompts)
    if longest + max_new_tokens > max_model_len:
        raise ValueError(
            f"longest prompt {longest} + {max_new_tokens} new tokens exceeds max_model_len "
            f"{max_model_len}"
        )


def check_reference(
    reference: ReferenceReport,
    *,
    checkpoint_sha256: str,
    block_size: int,
    stop_token_ids: tuple[int, ...],
    prompt_ids: set[str],
) -> None:
    """Raises ValueError unless the reference report is the same drafter, settings and prompts."""
    if not reference.complete:
        raise ValueError("the reference bench-tau report is incomplete")
    if reference.checkpoint_sha256 != checkpoint_sha256:
        raise ValueError(
            f"reference checkpoint {reference.checkpoint_sha256} != exported {checkpoint_sha256}"
        )
    if reference.block_size != block_size:
        raise ValueError(f"reference block size {reference.block_size} != {block_size}")
    if set(reference.stop_token_ids) != set(stop_token_ids):
        raise ValueError("reference stop token ids differ from the prompt set's")
    ref_ids = {r.prompt_id for r in reference.results}
    if ref_ids != prompt_ids:
        raise ValueError(
            f"reference prompts differ: {len(prompt_ids - ref_ids)} missing, "
            f"{len(ref_ids - prompt_ids)} extra"
        )


def run_benchmarks(
    prompt_set: PromptSet,
    generate: Callable[[Sequence[EncodedPrompt]], Sequence[Sequence[int]]],
    snapshot: Callable[[], Sequence[NamedMetric]],
) -> list[BenchmarkCounts]:
    """Generate each benchmark in order, taking counter deltas around its generate call."""
    counts = []
    for benchmark in prompt_set.benchmarks():
        group = [p for p in prompt_set.prompts if p.benchmark == benchmark]
        before = snapshot()
        outputs = generate(group)
        after = snapshot()
        counts.append(
            BenchmarkCounts(
                benchmark=benchmark,
                prompts=len(group),
                drafts=counter(after, DRAFTS_METRIC) - counter(before, DRAFTS_METRIC),
                accepted=counter(after, ACCEPTED_METRIC) - counter(before, ACCEPTED_METRIC),
                output_sha256={p.id: output_sha256(o) for p, o in zip(group, outputs, strict=True)},
            )
        )
    return counts


def compare(counts: Sequence[BenchmarkCounts], reference: ReferenceReport) -> TauComparison:
    """Per-benchmark τ in vLLM vs our evaluator, plus how many outputs differ."""
    verdicts = []
    for run in counts:
        ref = [
            r
            for r in reference.results
            if r.benchmark == run.benchmark and r.prompt_id in run.output_sha256
        ]
        ref_sha = {r.prompt_id: r.output_sha256 for r in ref}
        shared = [pid for pid in run.output_sha256 if pid in ref_sha]
        verdicts.append(
            BenchmarkVerdict(
                benchmark=run.benchmark,
                vllm_tau=run.tau,
                reference_tau=reference_tau(ref),
                divergent=sum(run.output_sha256[pid] != ref_sha[pid] for pid in shared),
                compared=len(shared),
            )
        )
    return TauComparison(
        benchmarks=tuple(verdicts),
        vllm_overall=_macro([v.vllm_tau for v in verdicts]),
        reference_overall=_macro([v.reference_tau for v in verdicts]),
    )


class TauPrompt(BaseModel):
    """One prompt of any real τ set, encoded by our evaluator's template.

    `group` is the bench/v1 benchmark or the long-tau slice; `bucket` the long-tau band (None for
    bench/v1); each prompt carries its own reply cap (long-output prompts decode 16,384).
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    group: str = Field(min_length=1)
    bucket: str | None = None
    domain: str | None = None
    ids: tuple[int, ...] = Field(min_length=1)
    max_new_tokens: int = Field(gt=0)


class TauPromptSet(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    target: str
    target_revision: str
    stop_token_ids: tuple[int, ...]
    prompts: tuple[TauPrompt, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "TauPromptSet":
        ids = [p.id for p in self.prompts]
        if len(set(ids)) != len(ids):
            duplicate = next(i for i in ids if ids.count(i) > 1)
            raise ValueError(f"prompt id {duplicate!r} appears twice: resume keys on ids")
        return self

    def sha256(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class VllmPromptTau(BaseModel):
    """One prompt's vLLM decode, counted both ways our evaluators count.

    `accepted_per_pass` is raw (drafts past a stop still count), as the depth eval's real stage and
    vLLM count; `tokens_per_pass` is stop-adjusted, as `bench_tau.stop_adjusted` counts.
    """

    model_config = ConfigDict(frozen=True)

    prompt_id: str
    group: str
    bucket: str | None
    domain: str | None
    prompt_tokens: int = Field(ge=1)
    accepted_per_pass: tuple[int, ...]
    tokens_per_pass: tuple[int, ...]
    generated_tokens: int = Field(ge=0)
    stopped: bool
    output_sha256: str


class VllmTauHeader(BaseModel):
    """What a resumed run must share with the partial report it extends."""

    model_config = ConfigDict(frozen=True)

    vllm: str
    run: str
    prompt_set: str
    prompt_set_sha256: str
    checkpoint_sha256: str
    block_size: int = Field(gt=0)
    max_model_len: int = Field(gt=0)
    max_num_seqs: int = Field(gt=0)
    # Reports before FP8 weights carry no field: they served bf16.
    draft_weights: DraftWeightFormat = "bf16"


class VllmTauReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    header: VllmTauHeader
    prompts_total: int = Field(ge=1)
    records: tuple[VllmPromptTau, ...] = ()
    # Summed over attempts: engine build (load, compile, graph capture) and generate calls.
    startup_seconds: float = Field(default=0.0, ge=0)
    decode_seconds: float = Field(default=0.0, ge=0)
    # Prompts whose tokens their steps cannot explain (last attempt); retried on resume.
    rejected: tuple["RejectedPrompt", ...] = ()

    @computed_field
    @property
    def complete(self) -> bool:
        return len(self.records) == self.prompts_total


class RejectedPrompt(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_id: str
    reason: str


def stop_adjust(
    accepted: Sequence[int], last_pass_tokens: Sequence[int], stops: frozenset[int]
) -> tuple[int, ...]:
    """Tokens per pass, cut at a stop among the last pass's accepted drafts (no bonus there).

    Mirrors `bench_tau.stop_adjusted`, which this module cannot import (torch).
    """
    tokens = [a + 1 for a in accepted]
    if accepted:
        for i, token in enumerate(last_pass_tokens[: accepted[-1]]):
            if token in stops:
                tokens[-1] = i + 1
                break
    return tuple(tokens)


def prompt_record(
    prompt: TauPrompt,
    token_ids: Sequence[int],
    per_step_accepted: Sequence[int],
    stops: frozenset[int],
    *,
    block_size: int,
) -> VllmPromptTau:
    """A vLLM output as a per-prompt record.

    The first token comes from prefill; pass i then commits accepted + 1 tokens, the last pass cut
    by the stop or the cap. Raises ValueError when the steps cannot have produced `token_ids`.
    A stop drafted past the cap is invisible here, unlike in `bench_tau` (vLLM never returns it).
    """
    if not token_ids:
        raise ValueError(f"{prompt.id}: vLLM returned no tokens")
    if any(not 0 <= a <= block_size for a in per_step_accepted):
        raise ValueError(
            f"{prompt.id}: accepted counts {list(per_step_accepted)} outside [0, {block_size}]"
        )
    before_last = 1 + sum(a + 1 for a in per_step_accepted[:-1])
    produced = before_last + (per_step_accepted[-1] + 1 if per_step_accepted else 0)
    shown = len(token_ids)
    # Near the cap vLLM runs undrafted steps that it does not count as spec steps.
    at_cap = shown == prompt.max_new_tokens and shown > produced
    fits = at_cap or (shown == 1 if not per_step_accepted else before_last < shown <= produced)
    if not fits:
        raise ValueError(
            f"{prompt.id}: {len(per_step_accepted)} passes producing {produced} tokens "
            f"cannot give {shown} returned tokens"
        )
    last = token_ids[before_last:produced] if per_step_accepted else []
    return VllmPromptTau(
        prompt_id=prompt.id,
        group=prompt.group,
        bucket=prompt.bucket,
        domain=prompt.domain,
        prompt_tokens=len(prompt.ids),
        accepted_per_pass=tuple(per_step_accepted),
        tokens_per_pass=stop_adjust(per_step_accepted, last, stops),
        generated_tokens=shown,
        stopped=token_ids[-1] in stops,
        output_sha256=output_sha256(token_ids),
    )


def max_model_len_for(prompt_set: TauPromptSet, cap: int, slack: int = 64) -> int:
    """The engine's context: the longest prompt plus its own reply cap, plus slack, within `cap`."""
    need = max(len(p.ids) + p.max_new_tokens for p in prompt_set.prompts)
    if need > cap:
        raise ValueError(f"a prompt plus its reply needs {need} tokens, past the {cap} limit")
    return min(need + slack, cap)


def check_resume(previous: VllmTauReport, header: VllmTauHeader, prompt_ids: set[str]) -> None:
    """Raises ValueError unless a partial report is the same run, export, set and engine."""
    if previous.header != header:
        raise ValueError(f"the saved report's header {previous.header} != this run's {header}")
    saved = [r.prompt_id for r in previous.records]
    if len(set(saved)) != len(saved):
        raise ValueError("the saved report holds a prompt twice")
    stale = [r for r in saved if r not in prompt_ids]
    if stale:
        raise ValueError(f"saved records name prompts not in the set: {stale[:3]}")


def pending_chunks(
    prompts: Sequence[TauPrompt], done: set[str], size: int
) -> list[list[TauPrompt]]:
    """The unfinished prompts in set order, in chunks of `size` (one engine call and save each)."""
    if size < 1:
        raise ValueError(f"chunk size must be >= 1, got {size}")
    todo = [p for p in prompts if p.id not in done]
    return [todo[i : i + size] for i in range(0, len(todo), size)]


def group_tau(records: Sequence[VllmPromptTau], *, raw: bool) -> dict[str, float]:
    """Pooled tokens per pass for each group, in first-seen order: `raw` counts accepted + 1, as
    the depth eval's real stage does; otherwise stop-adjusted, as `bench_tau` does."""
    out: dict[str, float] = {}
    for group in dict.fromkeys(r.group for r in records):
        chosen = [r for r in records if r.group == group]
        passes = [
            t
            for r in chosen
            for t in ((a + 1 for a in r.accepted_per_pass) if raw else r.tokens_per_pass)
        ]
        if passes:
            out[group] = sum(passes) / len(passes)
    return out


class GroupParity(BaseModel):
    model_config = ConfigDict(frozen=True)

    group: str
    vllm_tau: float
    reference_tau: float
    relative_gap: float
    passed: bool


def parity(
    vllm: dict[str, float], reference: dict[str, float], tolerance: float = 0.01
) -> list[GroupParity]:
    """Per group, vLLM τ against our loop's: within `tolerance` relative. Groups must match."""
    if not reference:
        raise ValueError("no groups to compare")
    if any(t <= 0 for t in reference.values()):
        raise ValueError(f"reference τ must be positive, got {reference}")
    if set(vllm) != set(reference):
        raise ValueError(f"groups differ: vLLM {sorted(vllm)}, reference {sorted(reference)}")
    rows = []
    for group, ours in reference.items():
        gap = vllm[group] / ours - 1
        rows.append(
            GroupParity(
                group=group,
                vllm_tau=vllm[group],
                reference_tau=ours,
                relative_gap=gap,
                passed=abs(gap) <= tolerance,
            )
        )
    return rows
