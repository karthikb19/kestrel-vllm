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


NO_EXTRA = ds.RowLicenses(articles={}, commits={})


def decode(ids: Sequence[int]) -> str:
    return "|".join(map(str, ids))


def encode(text: str) -> list[int]:
    return [int(t) for t in text.split("|")]


def test_rows_hold_the_prompt_text_and_its_metadata() -> None:
    rows = ds.rows_for(prompt_set(), decode, encode, NO_EXTRA)
    got = [(r.id, r.source, r.max_new_tokens, r.prompt_tokens, r.license, r.prompt) for r in rows]
    assert got == [
        ("gsm8k/1", "gsm8k", 1024, 3, "MIT", "5|6|7"),
        ("mt_bench/2", "mt_bench", 512, 1, "Apache-2.0", "8"),
    ]
    lines = ds.rows_jsonl(rows).splitlines()
    assert [ds.PromptRow.model_validate_json(line) for line in lines] == rows


def test_text_that_does_not_re_encode_to_the_ids_is_refused() -> None:
    with pytest.raises(ds.DatasetError, match="gsm8k/1"):
        ds.rows_for(prompt_set(), decode, lambda text: [*encode(text), 0], NO_EXTRA)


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


LICENSES = ds.RowLicenses(
    articles={"PMC123.1": "CC BY", "PMC9.2": "CC BY-NC"},
    commits={"Yuliang-Liu/MonkeyOCR@ac92e5cefaac": "Apache-2.0"},
    withheld=("mt_bench/2",),
)


@pytest.mark.parametrize(
    ("prompt_id", "license_"),
    [
        ("alpaca/3", "CC-BY-NC-4.0"),
        ("lt-wildchat-eb046eb1", "ODC-BY-1.0"),
        ("lt-long_output-hmmt_feb_2025-3", "CC-BY-NC-SA-4.0"),
        ("lt-long_doc-hansard-122A87F3-71CE", "Open Parliament Licence v3.0"),
        ("lt-long_doc_edit-pmc-PMC123.1", "CC BY"),
        ("ct-code_edit_patch-4-8k-near-Yuliang-Liu__MonkeyOCR@ac92e5cefaac", "Apache-2.0"),
    ],
)
def test_each_source_maps_to_its_licence(prompt_id: str, license_: str) -> None:
    assert ds.license_of(prompt_id, ds.source_of(prompt_id), LICENSES) == license_


@pytest.mark.parametrize(
    ("prompt_id", "match"),
    [
        ("newbench/1", "no licence"),
        ("lt-long_doc-pmc-PMC404.1", "no licence"),
        ("lt-long_doc-pmc-PMC9.2", "not CC0 or CC BY"),
        ("ct-code_read-4-8k-far-other__repo@ab", "no licence"),
        ("ct-code_read-4-8k-far-Yuliang-Liu__MonkeyOCR@0000aaaa", "no licence"),
    ],
)
def test_a_prompt_without_an_admitted_licence_is_refused(prompt_id: str, match: str) -> None:
    with pytest.raises(ds.DatasetError, match=match):
        ds.license_of(prompt_id, ds.source_of(prompt_id), LICENSES)


def test_a_pmc_id_needs_its_article() -> None:
    assert ds.article_of("lt-long_doc_edit-pmc-PMC12937735.1") == "PMC12937735.1"
    with pytest.raises(ds.DatasetError, match="not a PubMed Central"):
        ds.article_of("lt-long_doc-fr-2026-1")


def test_withheld_prompts_are_left_out() -> None:
    rows = ds.rows_for(prompt_set(), decode, encode, LICENSES)
    assert [r.id for r in rows] == ["gsm8k/1"]


@pytest.mark.parametrize(
    ("want_public", "is_private", "flip"),
    [(False, True, False), (True, True, True), (True, False, False)],
)
def test_publish_only_flips_a_private_repo_when_asked(
    want_public: bool, is_private: bool, flip: bool
) -> None:
    assert ds.plan_visibility("o/r", want_public, is_private) is flip


def test_a_public_repo_is_not_rebuilt_without_public() -> None:
    with pytest.raises(ds.DatasetError, match="--public"):
        ds.plan_visibility("o/r", want_public=False, is_private=False)


def test_the_shipped_licences_parse_and_are_admitted() -> None:
    licenses = ds.RowLicenses.model_validate_json((ROOT / "hf/dataset/licenses.json").read_text())
    assert licenses.commits and licenses.articles
    assert set(licenses.articles.values()) <= ds.ARTICLE_LICENSES
    for prompt_id in licenses.withheld:
        source = ds.source_of(prompt_id)
        with pytest.raises(ds.DatasetError, match="no licence"):
            ds.license_of(prompt_id, source, licenses)


def test_the_card_lists_every_fixed_licence() -> None:
    card = (ROOT / "hf/dataset/README.md").read_text()
    for license_ in ds.SOURCE_LICENSES.values():
        assert f"`{license_}`" in card


def test_the_notice_matches_the_shipped_licences() -> None:
    import re

    licenses = ds.RowLicenses.model_validate_json((ROOT / "hf/dataset/licenses.json").read_text())
    notice = (ROOT / "hf/dataset/NOTICE.md").read_text()
    headings = re.findall(r"^### (\S+) @ ([0-9a-f]+) \((.+)\)$", notice, re.MULTILINE)
    assert {f"{repo}@{sha}": spdx for repo, sha, spdx in headings} == licenses.commits
    assert len(headings) == len(licenses.commits)
    articles = re.findall(r"^\| \[(PMC[0-9.]+)\]\(.*?\| ([^|]+) \|$", notice, re.MULTILINE)
    assert dict(articles) == licenses.articles


def test_the_card_numbers_match_the_shipped_licences() -> None:
    licenses = ds.RowLicenses.model_validate_json((ROOT / "hf/dataset/licenses.json").read_text())
    card = (ROOT / "hf/dataset/README.md").read_text()
    repos = {key.rsplit("@", 1)[0] for key in licenses.commits}
    assert f"| `code-tau-v3` | {len(licenses.commits)} |" in card
    assert f"{len(repos)} public GitHub repositories" in card
    assert f"{len(licenses.withheld)} are left out" in card
    assert f"all {len(licenses.articles)} are CC BY" in card
    for prompt_id in licenses.withheld:
        assert f"`{ds.source_of(prompt_id)}`" in card


def test_the_card_licence_link_is_an_https_url() -> None:
    front = (ROOT / "hf/dataset/README.md").read_text().split("---")[1]
    link = next(line for line in front.splitlines() if line.startswith("license_link:"))
    assert link.split(": ", 1)[1].startswith("https://")
