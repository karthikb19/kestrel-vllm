"""The release's checks: what an export must hold, and how the smoke test scores a served run.

Pure pydantic and stdlib, so both the Modal images and the local entrypoint import it.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from kestrel_vllm.plugin.names import KDA_NOPE_ARCHITECTURE

# HF main as of 2026-11-04: the target Kestrel was trained and measured against.
TARGET = "Qwen/Qwen3-4B"
TARGET_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
RELEASE_FILES = (CONFIG_FILE, WEIGHTS_FILE)
DRAFTS_METRIC = "vllm:spec_decode_num_drafts"
ACCEPTED_METRIC = "vllm:spec_decode_num_accepted_tokens"
# Served τ measured 3.6-3.9 across bench/v1 and the long sets; a drafter that loads but drafts
# garbage sits near 1.
MIN_TAU = 2.5
REPO_ID_SLOT = "{{repo_id}}"

Mode = Literal["baseline", "kestrel"]

SMOKE_PROMPTS: tuple[str, ...] = (
    "Explain how a hash map handles collisions, in three short paragraphs.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "A train leaves at 3:15 pm and travels 210 km at 84 km/h. When does it arrive?",
    "Summarize the causes of the French Revolution in five bullet points.",
    "Write a haiku about debugging at midnight.",
    "What is the difference between a process and a thread? Answer for a beginner.",
    "Translate into French: 'The library opens at nine and closes at six on weekdays.'",
    "Write a SQL query that finds the top three customers by total order value.",
    "Give me a packing list for a three-day hiking trip in autumn.",
    "Solve for x: 3x + 7 = 2x - 5. Explain each step.",
    "Write a short email asking a colleague to review a pull request by Friday.",
    "Explain gradient descent using an analogy about walking down a hill.",
    "Write a bash one-liner that counts lines in every .py file under the current directory.",
    "List four pros and four cons of remote work.",
    "Describe how photosynthesis works in plain English.",
    "Write a JavaScript function that debounces another function, and explain how it works.",
)


class ExportError(ValueError):
    pass


class ExportCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    architecture: str
    block_size: int = Field(gt=0)
    num_hidden_layers: int = Field(gt=0)


def check_export(export_dir: Path) -> ExportCheck:
    """Refuse a folder that is not a complete KDA + NoPE export vLLM can load with this plugin."""
    for name in RELEASE_FILES:
        path = export_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ExportError(f"{export_dir} has no {name}, or it is empty")
    config = json.loads((export_dir / CONFIG_FILE).read_text())
    architectures = config.get("architectures")
    if architectures != [KDA_NOPE_ARCHITECTURE]:
        raise ExportError(f"architectures is {architectures!r}, not [{KDA_NOPE_ARCHITECTURE!r}]")
    for key in ("block_size", "num_hidden_layers"):
        value = config.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ExportError(f"config.json has no integer {key!r}")
    return ExportCheck(
        architecture=KDA_NOPE_ARCHITECTURE,
        block_size=config["block_size"],
        num_hidden_layers=config["num_hidden_layers"],
    )


def render_model_card(template: str, repo_id: str) -> str:
    """Fill the card's repo id; refuse a template without the slot or a repo id with no owner."""
    if REPO_ID_SLOT not in template:
        raise ValueError(f"the model card has no {REPO_ID_SLOT} slot")
    owner, _, name = repo_id.partition("/")
    if not owner or not name or "/" in name:
        raise ValueError(f"repo id {repo_id!r} is not <owner>/<name>")
    return template.replace(REPO_ID_SLOT, repo_id)


class NamedMetric(Protocol):
    name: str


def counter(metrics: Sequence[NamedMetric], name: str) -> int:
    """Sum of a vLLM counter over its label sets (one per engine)."""
    return int(sum(getattr(m, "value", 0) for m in metrics if m.name == name))


class Generation(BaseModel):
    """One engine's greedy outputs on `SMOKE_PROMPTS`, and its spec-decode counters."""

    model_config = ConfigDict(frozen=True)

    mode: Mode
    drafter: str | None
    plugin_entry_point: bool
    outputs: tuple[tuple[int, ...], ...]
    drafts: int = Field(ge=0)
    accepted: int = Field(ge=0)


class SmokeReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    drafter: str
    prompts: int
    exact_matches: int
    # Per prompt, where Kestrel's tokens first differ from the target's alone. Report only: bf16
    # verify passes flip near-tied argmaxes, and two target-only runs agree on 2 of 16 (2026-11-04).
    first_divergence: tuple[int | None, ...]
    tau: float | None
    plugin_entry_point: bool
    passed: bool
    failures: tuple[str, ...]


def first_divergence(a: Sequence[int], b: Sequence[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def tau(drafts: int, accepted: int) -> float | None:
    """Tokens per verify pass, the bonus token included."""
    return 1 + accepted / drafts if drafts else None


def smoke_report(
    baseline: Generation,
    kestrel: Generation,
    min_tau: float = MIN_TAU,
) -> SmokeReport:
    if baseline.mode != "baseline" or kestrel.mode != "kestrel":
        raise ValueError("pass the baseline generation first, then Kestrel's")
    if len(baseline.outputs) != len(kestrel.outputs) or not baseline.outputs:
        raise ValueError("the two runs must cover the same, non-empty prompt set")
    if baseline.drafts:
        raise ValueError("the baseline ran speculative decoding")
    forks = tuple(
        first_divergence(a, b) for a, b in zip(baseline.outputs, kestrel.outputs, strict=True)
    )
    matches = sum(f is None for f in forks)
    served_tau = tau(kestrel.drafts, kestrel.accepted)
    failures: list[str] = []
    if not kestrel.plugin_entry_point:
        failures.append("the kestrel_vllm entry point was not installed")
    if served_tau is None or served_tau < min_tau:
        failures.append(f"tau {served_tau} below {min_tau}")
    return SmokeReport(
        drafter=kestrel.drafter or "",
        prompts=len(forks),
        exact_matches=matches,
        first_divergence=forks,
        tau=served_tau,
        plugin_entry_point=kestrel.plugin_entry_point,
        passed=not failures,
        failures=tuple(failures),
    )
