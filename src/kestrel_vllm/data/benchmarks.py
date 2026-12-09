"""The benchmark prompt set: DSpark's nine Table 1 benchmarks, as upstream DeepSpec formats them.

Prompts come from DeepSpec's `eval_datasets/*.jsonl` at the vendored commit, so the formatting is
the paper's own. See knowledge/decisions/2026-11-04-public-benchmark-suite.md.
"""

import hashlib
import json
import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kestrel_vllm.data.prompt_records import MalformedRowError, Message

DEEPSPEC_COMMIT = "005e03b81cec38b7da6399833d609ee89a2587f2"
UPSTREAM_URL = (
    "https://raw.githubusercontent.com/deepseek-ai/DeepSpec/{commit}/eval_datasets/{file}"
)
BENCH_VERSION = "v1"
DEFAULT_PER_BENCHMARK = 40
# DeepSpec's DSpark configs use seed 42, which its evaluator's shuffle takes.
DEFAULT_SEED = 42

BenchmarkName = Literal[
    "gsm8k",
    "math500",
    "aime25",
    "mbpp",
    "humaneval",
    "livecodebench",
    "mt_bench",
    "alpaca",
    "arena_hard_v2",
]
Domain = Literal["math", "code", "chat"]


class BenchmarkSource(NamedTuple):
    name: BenchmarkName
    domain: Domain
    file: str
    rows: int
    sha256: str


# Table 1's column order; rows and hashes are upstream's files at DEEPSPEC_COMMIT.
BENCHMARKS: tuple[BenchmarkSource, ...] = (
    BenchmarkSource(
        "gsm8k",
        "math",
        "gsm8k.jsonl",
        1_319,
        "63330a20a17f416fdfca978ebcd5124f8da5546affb3a079b65a6e8daf42b41f",
    ),
    BenchmarkSource(
        "math500",
        "math",
        "math500.jsonl",
        500,
        "4f530d9d3126dca41c12a96e78ec0dd460b7202052ba86101c4da159cea33aac",
    ),
    BenchmarkSource(
        "aime25",
        "math",
        "aime25.jsonl",
        30,
        "b8835996839caa1d982c5bb9ecaeca636424f0b8ed9f33a40b084feb1c1766d0",
    ),
    BenchmarkSource(
        "mbpp",
        "code",
        "mbpp.jsonl",
        257,
        "019b981f7122e39ce58866cf93f4206511c72532cb537bbaf298753a0f128ba7",
    ),
    BenchmarkSource(
        "humaneval",
        "code",
        "humaneval.jsonl",
        164,
        "7aaed6a3987007ecee4851ee4572fde214aa2a36ae83fa21be9c5f443aa71675",
    ),
    BenchmarkSource(
        "livecodebench",
        "code",
        "livecodebench.jsonl",
        1_055,
        "40ed536492f331ac27b3b68506072366ca1d3a304b92c31d822574e778c87318",
    ),
    BenchmarkSource(
        "mt_bench",
        "chat",
        "mt-bench.jsonl",
        80,
        "df05defbcea350dff39f7d2996a7cba8a029e6e06069dfcdab11ceb998d743b0",
    ),
    BenchmarkSource(
        "alpaca",
        "chat",
        "alpaca.jsonl",
        52_002,
        "c1f1623ac08e4c4f024604bb2689a024963eb7eb9dbbc29e57dda5a11d87e07b",
    ),
    BenchmarkSource(
        "arena_hard_v2",
        "chat",
        "arena-hard-v2.jsonl",
        750,
        "e5fcce94ffb1a2ef2082b5c63ac36608f2b7faf00da13ecb94ce2adc649b7b91",
    ),
)
SOURCES: Mapping[BenchmarkName, BenchmarkSource] = {s.name: s for s in BENCHMARKS}


class BenchPrompt(BaseModel):
    """One benchmark prompt: upstream's first turn as a single user message."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    benchmark: BenchmarkName
    domain: Domain
    messages: tuple[Message, ...] = Field(min_length=1, max_length=1)

    @model_validator(mode="after")
    def _one_user_turn_in_its_domain(self) -> "BenchPrompt":
        if self.messages[0].role != "user":
            raise ValueError(f"{self.id}: the prompt must be one user message")
        if SOURCES[self.benchmark].domain != self.domain:
            raise ValueError(f"{self.id}: {self.benchmark} is not in domain {self.domain}")
        return self


class BenchFile(BaseModel):
    model_config = ConfigDict(frozen=True)

    benchmark: BenchmarkName
    file: str
    sha256: str
    rows: int = Field(ge=0)
    sampled: int = Field(ge=0)


class BenchManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: str
    deepspec_commit: str
    seed: int
    per_benchmark: int = Field(gt=0)
    prompts: int = Field(ge=0)
    files: tuple[BenchFile, ...]


def upstream_url(source: BenchmarkSource, commit: str = DEEPSPEC_COMMIT) -> str:
    return UPSTREAM_URL.format(commit=commit, file=source.file)


def check_sha256(source: BenchmarkSource, data: bytes) -> None:
    digest = hashlib.sha256(data).hexdigest()
    if digest != source.sha256:
        raise ValueError(f"{source.file}: sha256 {digest} is not the pinned {source.sha256}")


def jsonl_lines(text: str) -> list[str]:
    """Split on newlines only; `str.splitlines` would also split on U+2028 inside strings."""
    return text.split("\n")


def parse_upstream_line(source: BenchmarkSource, line: str, line_number: int) -> BenchPrompt:
    """One upstream row, `{"turns": [str, ...]}`; only the first turn is kept, as upstream does."""
    ref = f"{source.file}:{line_number}"
    try:
        row = json.loads(line)
    except json.JSONDecodeError as error:
        raise MalformedRowError(f"{ref}: not JSON ({error})") from error
    turns = row.get("turns") if isinstance(row, dict) else None
    if not isinstance(turns, list) or not turns or not all(isinstance(t, str) for t in turns):
        raise MalformedRowError(f"{ref}: needs a non-empty string list `turns`")
    if not turns[0]:
        raise MalformedRowError(f"{ref}: the first turn is empty")
    return BenchPrompt(
        id=f"{source.name}/{line_number}",
        benchmark=source.name,
        domain=source.domain,
        messages=(Message(role="user", content=turns[0]),),
    )


def parse_upstream_file(source: BenchmarkSource, data: bytes) -> list[BenchPrompt]:
    """Every row of an upstream file, after checking its pinned hash and row count."""
    check_sha256(source, data)
    prompts = [
        parse_upstream_line(source, line, number)
        for number, line in enumerate(jsonl_lines(data.decode("utf-8")), start=1)
        if line.strip()
    ]
    if len(prompts) != source.rows:
        raise ValueError(f"{source.file}: {len(prompts)} rows, expected {source.rows}")
    return prompts


def sample_benchmark(prompts: Sequence[BenchPrompt], n: int, seed: int) -> list[BenchPrompt]:
    """Upstream's sampling: a `random.Random(seed)` shuffle, then the first `n` (if more)."""
    if n < 1:
        raise ValueError(f"need at least one prompt per benchmark, got {n}")
    rows = list(prompts)
    if len(rows) > n:
        random.Random(seed).shuffle(rows)
        rows = rows[:n]
    return rows


def build_bench_set(
    files: Mapping[BenchmarkName, bytes],
    *,
    per_benchmark: int = DEFAULT_PER_BENCHMARK,
    seed: int = DEFAULT_SEED,
) -> tuple[list[BenchPrompt], BenchManifest]:
    """Sample every benchmark from its upstream file; all nine files are required."""
    missing = [s.name for s in BENCHMARKS if s.name not in files]
    if missing:
        raise ValueError(f"missing upstream files for {missing}")
    prompts: list[BenchPrompt] = []
    records: list[BenchFile] = []
    for source in BENCHMARKS:
        sampled = sample_benchmark(
            parse_upstream_file(source, files[source.name]), per_benchmark, seed
        )
        prompts.extend(sampled)
        records.append(
            BenchFile(
                benchmark=source.name,
                file=source.file,
                sha256=source.sha256,
                rows=source.rows,
                sampled=len(sampled),
            )
        )
    manifest = BenchManifest(
        version=BENCH_VERSION,
        deepspec_commit=DEEPSPEC_COMMIT,
        seed=seed,
        per_benchmark=per_benchmark,
        prompts=len(prompts),
        files=tuple(records),
    )
    return prompts, manifest


# The throughput bench's short band: GSM8K only, enough prompts for 32 concurrent requests.
SHORT_POOL_VERSION = "throughput-short-v1"
SHORT_POOL_SIZE = 128


def build_short_pool(
    gsm8k: bytes, *, n: int = SHORT_POOL_SIZE, seed: int = DEFAULT_SEED
) -> tuple[list[BenchPrompt], BenchManifest]:
    """`n` GSM8K prompts with bench/v1's sampling; with the same seed its first 40 are v1's."""
    source = SOURCES["gsm8k"]
    sampled = sample_benchmark(parse_upstream_file(source, gsm8k), n, seed)
    record = BenchFile(
        benchmark=source.name,
        file=source.file,
        sha256=source.sha256,
        rows=source.rows,
        sampled=len(sampled),
    )
    manifest = BenchManifest(
        version=SHORT_POOL_VERSION,
        deepspec_commit=DEEPSPEC_COMMIT,
        seed=seed,
        per_benchmark=n,
        prompts=len(sampled),
        files=(record,),
    )
    return sampled, manifest


def to_jsonl(prompts: Iterable[BenchPrompt]) -> str:
    return "".join(p.model_dump_json() + "\n" for p in prompts)


def from_jsonl(text: str) -> list[BenchPrompt]:
    prompts = [BenchPrompt.model_validate_json(line) for line in jsonl_lines(text) if line.strip()]
    ids = [p.id for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate prompt ids in the benchmark set")
    return prompts
