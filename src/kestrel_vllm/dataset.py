"""The Kestrel eval prompts: the τ prompt sets as readable rows, nothing else.

Each set ships one `prompts.jsonl`: the prompt text (Qwen3's chat template included), decoded
from the set's token ids, with its group, source, token budget and licence. Pure pydantic and
stdlib.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from kestrel_vllm.parity import PROMPTS_PATH
from kestrel_vllm.plugin.tau_check import TauPromptSet
from kestrel_vllm.release import TARGET, TARGET_REVISION

DEFAULT_DATASET = "karthikb19/kestrel-eval-prompts"
ROWS_FILE = "prompts.jsonl"
# long-tau-v3 ids are `lt-<group>-<source>-…`, except WildChat's `lt-wildchat-<hash>`.
LONG_TAU_GROUPS_WITH_SOURCE = frozenset({"long_doc", "long_doc_edit", "long_output"})
# code-tau ids: `ct-<group>-<band>-<near|far>-<owner>__<repo>@<sha>`; owners have no `_`.
CODE_TAU_ID = re.compile(r"^ct-[a-z_]+-\d+-\d+k-(?:near|far)-([A-Za-z0-9-]+)__(.+)@[0-9a-f]+$")
PMC_MARKER = "-pmc-"
# Each fixed source's terms as its own card or repo states them (checked 2026-12-09).
SOURCE_LICENSES: Mapping[str, str] = MappingProxyType(
    {
        "gsm8k": "MIT",
        "math500": "MIT",
        "aime25": "Non-commercial: problems (c) MAA; DeepSpec eval file MIT",
        "mbpp": "CC-BY-4.0",
        "humaneval": "MIT",
        "livecodebench": "CC (version unstated); problems from LeetCode, AtCoder, Codeforces",
        "mt_bench": "Apache-2.0",
        "alpaca": "CC-BY-NC-4.0",
        "arena_hard_v2": "Apache-2.0",
        "wildchat": "ODC-BY-1.0",
        "fr": "Public domain (US government work)",
        "hansard": "Open Parliament Licence v3.0",
        "aime_2025": "CC-BY-NC-SA-4.0",
        "hmmt_feb_2025": "CC-BY-NC-SA-4.0",
        "writingbench": "Apache-2.0",
    }
)
# PubMed Central articles were kept only under these (`license_code` in PMC's metadata).
ARTICLE_LICENSES = frozenset({"CC0", "CC BY"})


class EvalSet(NamedTuple):
    name: str
    prompts_path: str


SETS = (
    EvalSet("bench-v1", PROMPTS_PATH),
    EvalSet("long-tau-v3", "r1/vllm-bench/prompts/long-tau-v3.json"),
    EvalSet("code-tau-v3", "r1/vllm-bench/prompts/code-tau-v3.json"),
)


class DatasetError(ValueError):
    pass


class RowLicenses(BaseModel):
    """Per-item terms the fixed table can't hold: each PubMed Central article's and each repo's."""

    model_config = ConfigDict(frozen=True)

    # PMC id with version (`PMC12937735.1`) -> PMC's `license_code`.
    articles: dict[str, str]
    # `owner/repo@sha` -> SPDX id of the repo's licence at that commit.
    commits: dict[str, str]
    # Prompts left out of the public set: their repo had no licence at the commit used.
    withheld: tuple[str, ...] = ()


def repo_path(set_name: str, file: str) -> str:
    return f"{set_name}/{file}"


def source_of(prompt_id: str) -> str:
    """The benchmark, document source or GitHub repository a prompt came from, read from its id."""
    if prompt_id.startswith("ct-"):
        match = CODE_TAU_ID.match(prompt_id)
        if match is None:
            raise DatasetError(
                f"code-tau id {prompt_id!r} is not ct-<group>-<band>-<dist>-<repo>@<sha>"
            )
        return f"{match.group(1)}/{match.group(2)}"
    if prompt_id.startswith("lt-"):
        parts = prompt_id.split("-")
        if len(parts) < 3:
            raise DatasetError(f"long-tau id {prompt_id!r} has no source")
        return parts[2] if parts[1] in LONG_TAU_GROUPS_WITH_SOURCE else parts[1]
    benchmark, sep, _ = prompt_id.partition("/")
    if not sep or not benchmark:
        raise DatasetError(f"bench id {prompt_id!r} is not <benchmark>/<n>")
    return benchmark


def article_of(prompt_id: str) -> str:
    """The PubMed Central id (with version) a long-tau document prompt was cut from."""
    _, sep, article = prompt_id.partition(PMC_MARKER)
    if not sep or not article.startswith("PMC"):
        raise DatasetError(f"{prompt_id!r} is not a PubMed Central prompt")
    return article


def license_of(prompt_id: str, source: str, licenses: RowLicenses) -> str:
    """The terms a prompt's text is under; every row must have one, so an unknown source fails."""
    if prompt_id.startswith("ct-"):
        found = licenses.commits.get(f"{source}@{prompt_id.rsplit('@', 1)[1]}")
    elif source == "pmc":
        found = licenses.articles.get(article_of(prompt_id))
        if found is not None and found not in ARTICLE_LICENSES:
            raise DatasetError(f"{prompt_id}: licence {found!r} is not CC0 or CC BY")
    else:
        found = SOURCE_LICENSES.get(source)
    if found is None:
        raise DatasetError(f"{prompt_id}: no licence recorded for {source!r}")
    return found


def plan_visibility(repo_id: str, want_public: bool, is_private: bool) -> bool:
    """Whether to make the repo public after the build; never rebuild a public repo by accident."""
    if not want_public and not is_private:
        raise DatasetError(f"{repo_id} is public; pass --public to rebuild it as public")
    return want_public and is_private


class PromptRow(BaseModel):
    """One prompt as text, decoded by Qwen3's tokenizer (chat template included)."""

    model_config = ConfigDict(frozen=True)

    id: str
    set: str
    group: str
    bucket: str | None
    source: str
    max_new_tokens: int = Field(gt=0)
    prompt_tokens: int = Field(gt=0)
    license: str = Field(min_length=1)
    prompt: str


def check_set(name: str, prompt_set: TauPromptSet) -> None:
    if prompt_set.name != name:
        raise DatasetError(f"expected {name!r}, the file holds {prompt_set.name!r}")
    if (prompt_set.target, prompt_set.target_revision) != (TARGET, TARGET_REVISION):
        raise DatasetError(f"{name}: the set is not tokenized for {TARGET}@{TARGET_REVISION}")


def rows_for(
    prompt_set: TauPromptSet,
    decode: Callable[[Sequence[int]], str],
    encode: Callable[[str], Sequence[int]],
    licenses: RowLicenses,
) -> list[PromptRow]:
    """Rows whose text re-encodes to the set's exact token ids, minus the withheld prompts."""
    rows = []
    for p in prompt_set.prompts:
        if p.id in licenses.withheld:
            continue
        text = decode(p.ids)
        if tuple(encode(text)) != p.ids:
            raise DatasetError(f"{p.id}: the decoded text does not re-encode to the same ids")
        source = source_of(p.id)
        rows.append(
            PromptRow(
                id=p.id,
                set=prompt_set.name,
                group=p.group,
                bucket=p.bucket,
                source=source,
                max_new_tokens=p.max_new_tokens,
                prompt_tokens=len(p.ids),
                license=license_of(p.id, source, licenses),
                prompt=text,
            )
        )
    return rows


def rows_jsonl(rows: Sequence[PromptRow]) -> str:
    return "".join(r.model_dump_json() + "\n" for r in rows)
