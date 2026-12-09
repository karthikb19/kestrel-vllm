"""Time each served step's drafter work (`propose`) and the whole step, from CUDA events.

Enabled by `SPEC_DEC_STEP_TIMING=<path.jsonl>` in the server's environment: the plugin wraps the
speculators' `propose` (`register.patch_step_timing`). Each step records two events on the
current stream, one before and one after `propose`; nothing waits on them. Finished events are
read with a non-blocking query on later steps and written in batches of `StepBatch` lines:

- `propose_ms`: GPU time from the start of `propose` to its end (the drafter's share of a step:
  context K/V, KDA commits, the draft passes, any eager prefill commits);
- `cycle_ms`: from one `propose` start to the next (one whole engine step: target forward,
  sampling, verification and the drafter);
- `mixed`: whether that step scheduled a run longer than a verify block (a prefill chunk).

vLLM-free: the event factory is injectable, so tests run on CPU.
"""

import functools
import inspect
import itertools
import json
import os
import time
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

STEP_TIMING_ENV = "SPEC_DEC_STEP_TIMING"
# Steps per written line: a 60 s cell at ~30 ms a step writes ~20 lines.
BATCH_STEPS = 100
# A line is also written once its first step is this old, so a cell's steps land before it ends.
BATCH_SECONDS = 2.0


class TimingEvent(Protocol):
    """The part of `torch.cuda.Event` the timer uses."""

    def record(self) -> None: ...

    def query(self) -> bool: ...

    def elapsed_time(self, end: "TimingEvent") -> float: ...


class InputBatchLike(Protocol):
    """The part of vLLM's input batch the timer reads."""

    num_reqs: int
    num_scheduled_tokens: Sequence[int]


class SpeculatorLike(Protocol):
    """The part of a DSpark speculator the timer reads."""

    num_speculative_steps: int


class StepBatch(BaseModel):
    """One written line: consecutive resolved steps."""

    model_config = ConfigDict(frozen=True)

    propose_ms: tuple[float, ...]
    cycle_ms: tuple[float | None, ...]
    mixed: tuple[bool, ...]


class StepTimingSummary(BaseModel):
    """Medians over some steps; `decode_*` over the steps with no prefill run."""

    model_config = ConfigDict(frozen=True)

    steps: int
    decode_steps: int
    # Steps left out as idle gaps (cycles over the cutoff): a slow prefill step would count here.
    dropped: int = 0
    propose_ms: float
    cycle_ms: float
    decode_propose_ms: float
    decode_cycle_ms: float
    propose_share: float


class StepTimer:
    """Records events around each `propose` and writes resolved steps to `path` in batches.

    A line is written every `batch_steps` steps or `batch_seconds`, so a repeat's window read by
    line can lose up to ~2 s of its last steps to the next repeat; medians are unaffected for
    windows of 30 s or more.
    """

    def __init__(
        self,
        path: Path,
        make_event: Callable[[], TimingEvent],
        batch_steps: int = BATCH_STEPS,
        batch_seconds: float = BATCH_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if batch_steps < 1:
            raise ValueError(f"batch_steps must be positive, got {batch_steps}")
        self.path = path
        self.make_event = make_event
        self.batch_steps = batch_steps
        self.batch_seconds = batch_seconds
        self.clock = clock
        self._opened = clock()
        self._pending: deque[tuple[TimingEvent, TimingEvent, bool]] = deque()
        self._last_start: TimingEvent | None = None
        self._propose: list[float] = []
        self._cycle: list[float | None] = []
        self._mixed: list[bool] = []
        self.depth = 0

    def begin(self) -> TimingEvent:
        event = self.make_event()
        event.record()
        return event

    def end(self, start: TimingEvent, mixed: bool) -> None:
        """Queue one finished `propose` (its start event from `begin`), then drain what's done."""
        stop = self.make_event()
        stop.record()
        self._pending.append((start, stop, mixed))
        self.drain(block=False)

    def drain(self, block: bool) -> None:
        """Resolve finished steps in order; `block` waits for all (at exit)."""
        while self._pending:
            start, stop, mixed = self._pending[0]
            if not block and not stop.query():
                return
            self._pending.popleft()
            self._propose.append(start.elapsed_time(stop))
            previous = self._last_start
            self._cycle.append(previous.elapsed_time(start) if previous is not None else None)
            self._mixed.append(mixed)
            self._last_start = start
            if len(self._propose) == 1:
                self._opened = self.clock()
            full = len(self._propose) >= self.batch_steps
            if full or self.clock() - self._opened >= self.batch_seconds:
                self.flush()

    def flush(self) -> None:
        if not self._propose:
            return
        batch = StepBatch(
            propose_ms=tuple(self._propose), cycle_ms=tuple(self._cycle), mixed=tuple(self._mixed)
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as out:
            out.write(batch.model_dump_json() + "\n")
        self._propose, self._cycle, self._mixed = [], [], []

    def reset_cycle(self) -> None:
        """Forget the last start, so an idle gap (between cells) is not counted as a step."""
        self._last_start = None


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def read_batches(text: str) -> list[StepBatch]:
    return [StepBatch.model_validate_json(line) for line in text.splitlines() if line.strip()]


def summarize_steps(batches: Sequence[StepBatch], max_cycle_ms: float) -> StepTimingSummary:
    """Medians over every step whose own cycle (its start to the next step's start) is known and
    at most `max_cycle_ms`; longer cycles are idle gaps (the server waiting), not work."""
    steps = [
        (p, mixed, c)
        for batch in batches
        for p, c, mixed in zip(batch.propose_ms, batch.cycle_ms, batch.mixed, strict=True)
    ]
    propose: list[float] = []
    cycle: list[float] = []
    decode_propose: list[float] = []
    decode_cycle: list[float] = []
    dropped = 0
    # A batch line's cycle_ms[j] ends at step j's start, so step j's own cycle is entry j + 1's.
    for (p, mixed, _), (_, _, own) in itertools.pairwise(steps):
        if own is None:
            continue
        if own > max_cycle_ms:
            dropped += 1
            continue
        propose.append(p)
        cycle.append(own)
        if not mixed:
            decode_propose.append(p)
            decode_cycle.append(own)
    return StepTimingSummary(
        steps=len(propose),
        decode_steps=len(decode_propose),
        dropped=dropped,
        propose_ms=_median(propose),
        cycle_ms=_median(cycle),
        decode_propose_ms=_median(decode_propose),
        decode_cycle_ms=_median(decode_cycle),
        propose_share=sum(propose) / sum(cycle) if cycle else float("nan"),
    )


def timing_path() -> Path | None:
    value = os.environ.get(STEP_TIMING_ENV, "")
    return Path(value) if value else None


def batch_lines(path: Path) -> int:
    """Lines written so far (0 if the file doesn't exist yet)."""
    return len(path.read_text().splitlines()) if path.exists() else 0


def batches_since(path: Path, start_line: int) -> list[StepBatch]:
    if not path.exists():
        return []
    return read_batches("\n".join(path.read_text().splitlines()[start_line:]))


def dump_summary(summary: StepTimingSummary, **labels: str | int) -> str:
    """One JSON line; NaN medians (a cell with no timed steps) become null, as strict JSON needs."""
    fields = {
        k: None if isinstance(v, float) and v != v else v for k, v in summary.model_dump().items()
    }
    return json.dumps(labels | fields)


_TIMER: list[StepTimer] = []


def process_timer() -> StepTimer | None:
    """This process's timer (made on first use), or None when step timing is off."""
    path = timing_path()
    if path is None:
        return None
    if not _TIMER:
        import torch

        _TIMER.append(StepTimer(path, lambda: torch.cuda.Event(enable_timing=True)))
    return _TIMER[0]


ProposeFn = Callable[..., object]


def timed_propose(
    original: ProposeFn,
    signature: inspect.Signature | None = None,
    get_timer: Callable[[], StepTimer | None] = process_timer,
) -> ProposeFn:
    """`original` (a speculator's `propose`) timed by `get_timer()`'s timer; `signature` names
    its arguments when `original` takes only *args/**kwargs (default: its own).

    Untimed when timing is off, inside another timed `propose` (a subclass calling its base), on
    dummy runs and while a CUDA graph is being captured.
    """
    import torch

    signature = signature or inspect.signature(original)

    @functools.wraps(original)
    def propose(self: SpeculatorLike, *args: object, **kwargs: object) -> object:
        timer = get_timer()
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if timer is None or timer.depth or capturing:
            return original(self, *args, **kwargs)
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        if bound.arguments.get("dummy_run"):
            return original(self, *args, **kwargs)
        batch: InputBatchLike | None = bound.arguments.get("input_batch")
        if batch is None:
            return original(self, *args, **kwargs)
        block = int(self.num_speculative_steps) + 1
        scheduled = batch.num_scheduled_tokens[: batch.num_reqs]
        mixed = len(scheduled) > 0 and int(max(scheduled)) > block
        timer.depth += 1
        start = timer.begin()
        try:
            return original(self, *args, **kwargs)
        finally:
            timer.depth -= 1
            timer.end(start, mixed)

    propose.spec_dec_timed = True  # type: ignore[attr-defined]
    return propose
