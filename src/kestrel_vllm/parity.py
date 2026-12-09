"""bench/v1 parity: does the installed plugin serve Kestrel the way the in-repo plugin did?

The reference is the training repo's own vLLM run of the same checkpoint on the same 350
prompts (vLLM 0.34.0, H100, greedy). Both sides are scored by the same synced `tau_check` code,
paired by prompt. Pure pydantic and stdlib, so the local entrypoint and the vLLM image both import
it.
"""

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from kestrel_vllm.plugin.tau_check import (
    GroupParity,
    TauPromptSet,
    VllmPromptTau,
    VllmTauReport,
    group_tau,
    parity,
)
from kestrel_vllm.release import TARGET, TARGET_REVISION

PARITY_SET = "bench-v1"
PROMPTS_PATH = "r1/vllm-bench/prompts/bench-v1.json"
REFERENCE_PATH = "r1/D/u2-kdanope-k128-1203-D-k128-kda-nope-step25224/vllm-tau/bench-v1.json"
# The reference run's engine settings (the training repo's vLLM bench job), so batching matches.
MAX_NUM_SEQS = 64
CHUNK_PROMPTS = 64
TARGET_MAX_POSITIONS = 40_960
# The training repo's vLLM-vs-evaluator parity bar; the same engine and code land well inside it.
TOLERANCE = 0.01
# A preempted request can re-sample outside a spec step and be rejected; a few are normal.
MIN_RECORDED = 0.95


class ParityInputError(ValueError):
    pass


def check_inputs(prompt_set: TauPromptSet, reference: VllmTauReport) -> None:
    """Refuse a prompt set or reference that is not the run this check compares against."""
    if prompt_set.name != PARITY_SET:
        raise ParityInputError(f"prompt set is {prompt_set.name!r}, not {PARITY_SET!r}")
    if (prompt_set.target, prompt_set.target_revision) != (TARGET, TARGET_REVISION):
        raise ParityInputError(
            f"prompt set targets {prompt_set.target}@{prompt_set.target_revision}"
        )
    if reference.header.prompt_set_sha256 != prompt_set.sha256():
        raise ParityInputError("the reference was decoded from a different prompt set")
    if reference.header.draft_weights != "bf16":
        raise ParityInputError(f"the reference served {reference.header.draft_weights} weights")
    if not reference.complete:
        raise ParityInputError("the reference report is incomplete")


def check_served(
    reference: VllmTauReport, checkpoint_sha256: str, vllm_version: str, max_num_seqs: int
) -> None:
    """Refuse a run that would serve a different checkpoint or engine than the reference did."""
    header = reference.header
    if checkpoint_sha256 != header.checkpoint_sha256:
        raise ParityInputError("the served export comes from a different checkpoint")
    if vllm_version != header.vllm:
        raise ParityInputError(f"vLLM {vllm_version} != the reference's {header.vllm}")
    if max_num_seqs != header.max_num_seqs:
        raise ParityInputError(
            f"max_num_seqs {max_num_seqs} != the reference's {header.max_num_seqs}"
        )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_hashes(folder: Path, names: Sequence[str]) -> dict[str, str]:
    return {n: file_sha256(folder / n) for n in names}


def mismatched_files(folder: Path, expected: Mapping[str, str]) -> list[str]:
    """The expected files missing from `folder` or whose sha256 differs."""
    return [
        n
        for n, digest in expected.items()
        if not (folder / n).is_file() or file_sha256(folder / n) != digest
    ]


def pooled_tau(records: Sequence[VllmPromptTau]) -> float:
    """Stop-adjusted tokens per pass over every prompt, as bench/v1 is scored."""
    passes = [t for r in records for t in r.tokens_per_pass]
    if not passes:
        raise ValueError("no verify passes to pool")
    return sum(passes) / len(passes)


class ParityReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    drafter: str
    prompts: int = Field(ge=1)
    recorded: int = Field(ge=0)
    rejected: int = Field(ge=0)
    pooled_tau: float
    reference_pooled_tau: float
    relative_gap: float
    # Per benchmark, report only: small groups are noisier than the pooled bar.
    groups: tuple[GroupParity, ...]
    # Replies byte-identical to the reference's: high when the served code is the same.
    same_outputs: int = Field(ge=0)
    passed: bool
    failures: tuple[str, ...]


def parity_report(
    drafter: str,
    records: Sequence[VllmPromptTau],
    rejected: int,
    reference: VllmTauReport,
    tolerance: float = TOLERANCE,
) -> ParityReport:
    """Ours against the reference on the prompts we recorded, paired by prompt id."""
    if not records:
        raise ValueError("no prompts recorded")
    by_id = {r.prompt_id: r for r in reference.records}
    unknown = [r.prompt_id for r in records if r.prompt_id not in by_id]
    if unknown:
        raise ValueError(f"prompts not in the reference: {unknown[:3]}")
    paired = [by_id[r.prompt_id] for r in records]
    ours, theirs = pooled_tau(records), pooled_tau(paired)
    gap = ours / theirs - 1
    groups = parity(group_tau(records, raw=False), group_tau(paired, raw=False), tolerance)
    same = sum(a.output_sha256 == b.output_sha256 for a, b in zip(records, paired, strict=True))
    failures: list[str] = []
    if len(records) < MIN_RECORDED * reference.prompts_total:
        failures.append(f"only {len(records)}/{reference.prompts_total} prompts recorded")
    if abs(gap) > tolerance:
        failures.append(
            f"pooled τ {ours:.3f} vs {theirs:.3f} ({gap:+.2%}) is past ±{tolerance:.0%}"
        )
    return ParityReport(
        drafter=drafter,
        prompts=reference.prompts_total,
        recorded=len(records),
        rejected=rejected,
        pooled_tau=ours,
        reference_pooled_tau=theirs,
        relative_gap=gap,
        groups=tuple(groups),
        same_outputs=same,
        passed=not failures,
        failures=tuple(failures),
    )
