"""The eval prompts: source ids, rows that are exactly the prompt, and the card."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from kestrel_vllm import dataset as ds
from kestrel_vllm.plugin.tau_check import TauPrompt, TauPromptSet
from kestrel_vllm.release import TARGET, TARGET_REVISION

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("prompt_id", "source"),
    [
        ("gsm8k/589", "gsm8k"),
        ("arena_hard_v2/12", "arena_hard_v2"),
        ("lt-wildchat-eb046eb1ba0e0abe1195a66d8a1d0ba2", "wildchat"),
        ("lt-long_doc-fr-2026-15294", "fr"),
        ("lt-long_doc_edit-pmc-123", "pmc"),
        ("lt-long_doc-hansard-9", "hansard"),
        ("lt-long_output-hmmt_feb_2025-3", "hmmt_feb_2025"),
        (
            "ct-code_edit_patch-4-8k-near-Yuliang-Liu__MonkeyOCR@ac92e5cefaac",
            "Yuliang-Liu/MonkeyOCR",
        ),
        ("ct-code_read-16-32k-far-ACE-Music__ACE-Step-1.5@0123abcd", "ACE-Music/ACE-Step-1.5"),
        ("ct-code_edit_rewrite-8-16k-far-a-b__snake_case_repo@ff", "a-b/snake_case_repo"),
    ],
)
def test_source_is_read_from_the_id(prompt_id: str, source: str) -> None:
    assert ds.source_of(prompt_id) == source


@pytest.mark.parametrize(
    "prompt_id",
    ["gsm8k", "/3", "lt-x", "ct-code_read-4-8k-near-owner__repo", "ct-code_read-4-8k-mid-o__r@ab"],
)
def test_an_unparseable_id_is_refused(prompt_id: str) -> None:
    with pytest.raises(ds.DatasetError):
        ds.source_of(prompt_id)


def prompt_set(name: str = "bench-v1", revision: str = TARGET_REVISION) -> TauPromptSet:
    return TauPromptSet(
        name=name,
        target=TARGET,
        target_revision=revision,
        stop_token_ids=(2,),
        prompts=(
            TauPrompt(id="gsm8k/1", group="gsm8k", ids=(5, 6, 7), max_new_tokens=1024),
            TauPrompt(id="mt_bench/2", group="mt_bench", ids=(8,), max_new_tokens=512),
        ),
    )


def decode(ids: Sequence[int]) -> str:
    return "|".join(map(str, ids))


def encode(text: str) -> list[int]:
    return [int(t) for t in text.split("|")]


def test_rows_hold_the_prompt_text_and_its_metadata() -> None:
    rows = ds.rows_for(prompt_set(), decode, encode)
    assert [(r.id, r.source, r.max_new_tokens, r.prompt_tokens, r.prompt) for r in rows] == [
        ("gsm8k/1", "gsm8k", 1024, 3, "5|6|7"),
        ("mt_bench/2", "mt_bench", 512, 1, "8"),
    ]
    lines = ds.rows_jsonl(rows).splitlines()
    assert [ds.PromptRow.model_validate_json(line) for line in lines] == rows


def test_text_that_does_not_re_encode_to_the_ids_is_refused() -> None:
    with pytest.raises(ds.DatasetError, match="gsm8k/1"):
        ds.rows_for(prompt_set(), decode, lambda text: [*encode(text), 0])


def test_a_set_for_another_target_revision_is_refused() -> None:
    with pytest.raises(ds.DatasetError, match="not tokenized"):
        ds.check_set("bench-v1", prompt_set(revision="0" * 40))


def test_the_set_name_must_match() -> None:
    ds.check_set("bench-v1", prompt_set())
    with pytest.raises(ds.DatasetError, match="expected"):
        ds.check_set("bench-v1", prompt_set("long-tau-v3"))


def test_the_card_configs_point_at_each_sets_rows() -> None:
    card = (ROOT / "hf/dataset/README.md").read_text()
    front = card.split("---")[1]
    for eval_set in ds.SETS:
        assert f"config_name: {eval_set.name}" in front
        assert f"data_files: {ds.repo_path(eval_set.name, ds.ROWS_FILE)}" in front


def test_the_bench_set_is_the_one_parity_reads() -> None:
    from kestrel_vllm.parity import PARITY_SET

    assert tuple(s.name for s in ds.SETS) == (PARITY_SET, "long-tau-v3", "code-tau-v3")
