"""bench/v1 parity: input checks, pairing, pooled τ and the pass bar."""

from pathlib import Path

import pytest

from kestrel_vllm import parity as par
from kestrel_vllm.plugin.tau_check import (
    TauPrompt,
    TauPromptSet,
    VllmPromptTau,
    VllmTauHeader,
    VllmTauReport,
)
from kestrel_vllm.release import TARGET, TARGET_REVISION


def prompt_set(**overrides: object) -> TauPromptSet:
    fields: dict[str, object] = {
        "name": par.PARITY_SET,
        "target": TARGET,
        "target_revision": TARGET_REVISION,
        "stop_token_ids": (2,),
        "prompts": (
            TauPrompt(id="a", group="gsm8k", ids=(1, 2), max_new_tokens=8),
            TauPrompt(id="b", group="mt_bench", ids=(3,), max_new_tokens=8),
        ),
    }
    fields.update(overrides)
    return TauPromptSet.model_validate(fields)


def record(
    prompt_id: str, tokens: tuple[int, ...], group: str = "gsm8k", sha: str = "x"
) -> VllmPromptTau:
    return VllmPromptTau(
        prompt_id=prompt_id,
        group=group,
        bucket=None,
        domain=None,
        prompt_tokens=1,
        accepted_per_pass=tuple(t - 1 for t in tokens),
        tokens_per_pass=tokens,
        generated_tokens=sum(tokens),
        stopped=True,
        output_sha256=sha,
    )


def reference(records: tuple[VllmPromptTau, ...], **header: object) -> VllmTauReport:
    fields: dict[str, object] = {
        "vllm": "0.34.0",
        "run": "D/kestrel",
        "prompt_set": par.PARITY_SET,
        "prompt_set_sha256": prompt_set().sha256(),
        "checkpoint_sha256": "c",
        "block_size": 7,
        "max_model_len": 100,
        "max_num_seqs": 64,
    }
    fields.update(header)
    return VllmTauReport(
        header=VllmTauHeader.model_validate(fields), prompts_total=len(records), records=records
    )


REF = reference((record("a", (4, 4)), record("b", (2, 2), group="mt_bench")))


def test_matching_inputs_pass() -> None:
    par.check_inputs(prompt_set(), REF)


@pytest.mark.parametrize(
    ("ps", "ref", "match"),
    [
        (prompt_set(name="long-tau-v3"), REF, "bench-v1"),
        (prompt_set(target_revision="main"), REF, "targets"),
        (prompt_set(stop_token_ids=(9,)), REF, "different prompt set"),
        (prompt_set(), reference(REF.records, draft_weights="fp8-kda"), "fp8-kda"),
        (prompt_set(), REF.model_copy(update={"prompts_total": 3}), "incomplete"),
    ],
)
def test_mismatched_inputs_are_refused(ps: TauPromptSet, ref: VllmTauReport, match: str) -> None:
    with pytest.raises(par.ParityInputError, match=match):
        par.check_inputs(ps, ref)


def test_pooled_tau_pools_passes_not_prompts() -> None:
    assert par.pooled_tau([record("a", (4, 4)), record("b", (1,))]) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="no verify passes"):
        par.pooled_tau([record("a", ())])


def test_an_identical_run_passes() -> None:
    report = par.parity_report("volume", REF.records, 0, REF)
    assert report.passed and report.relative_gap == 0 and report.same_outputs == 2
    assert {g.group for g in report.groups} == {"gsm8k", "mt_bench"}


def test_a_gap_past_the_tolerance_fails() -> None:
    ours = (record("a", (4, 4), sha="y"), record("b", (2, 1), group="mt_bench"))
    report = par.parity_report("volume", ours, 0, REF)
    assert not report.passed
    assert report.relative_gap == pytest.approx(11 / 12 - 1)
    assert report.same_outputs == 1


def test_pairs_by_prompt_when_some_are_rejected() -> None:
    ref = reference((*(record(str(i), (3,)) for i in range(40)), record("z", (7,))))
    ours = tuple(record(str(i), (3,)) for i in range(40))
    report = par.parity_report("volume", ours, 1, ref)
    assert report.passed and report.reference_pooled_tau == pytest.approx(3.0)
    too_few = par.parity_report("volume", ours[:5], 36, ref)
    assert not too_few.passed and any("recorded" in f for f in too_few.failures)


def test_unknown_or_no_prompts_are_refused() -> None:
    with pytest.raises(ValueError, match="not in the reference"):
        par.parity_report("volume", (record("q", (3,)),), 0, REF)
    with pytest.raises(ValueError, match="no prompts"):
        par.parity_report("volume", (), 0, REF)


def test_mismatched_files_compares_hashes(tmp_path: Path) -> None:
    (tmp_path / "x").write_bytes(b"1")
    (tmp_path / "y").write_bytes(b"2")
    expected = par.file_hashes(tmp_path, ["x", "y"])
    assert par.mismatched_files(tmp_path, expected) == []
    (tmp_path / "y").write_bytes(b"3")
    assert par.mismatched_files(tmp_path, {**expected, "z": "0" * 64}) == ["y", "z"]


def test_the_served_checkpoint_and_engine_must_match() -> None:
    par.check_served(REF, "c", "0.34.0", 64)
    with pytest.raises(par.ParityInputError, match="different checkpoint"):
        par.check_served(REF, "other", "0.34.0", 64)
    with pytest.raises(par.ParityInputError, match="vLLM"):
        par.check_served(REF, "c", "0.35.0", 64)
    with pytest.raises(par.ParityInputError, match="max_num_seqs"):
        par.check_served(REF, "c", "0.34.0", 32)
