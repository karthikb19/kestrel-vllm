"""The Kestrel eval prompts: the τ prompt sets as readable rows, nothing else.

Each set ships one `prompts.jsonl`: the prompt text (Qwen3's chat template included), decoded
from the set's token ids, with its group, source and token budget. Pure pydantic and stdlib.
"""

import re
from collections.abc import Callable, Sequence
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
) -> list[PromptRow]:
    """Rows whose text re-encodes to the set's exact token ids, so the text alone is the prompt."""
    rows = []
    for p in prompt_set.prompts:
        text = decode(p.ids)
        if tuple(encode(text)) != p.ids:
            raise DatasetError(f"{p.id}: the decoded text does not re-encode to the same ids")
        rows.append(
            PromptRow(
                id=p.id,
                set=prompt_set.name,
                group=p.group,
                bucket=p.bucket,
                source=source_of(p.id),
                max_new_tokens=p.max_new_tokens,
                prompt_tokens=len(p.ids),
                prompt=text,
            )
        )
    return rows


def rows_jsonl(rows: Sequence[PromptRow]) -> str:
    return "".join(r.model_dump_json() + "\n" for r in rows)
