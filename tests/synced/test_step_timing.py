from pathlib import Path
from types import SimpleNamespace

import pytest

from kestrel_vllm.plugin.step_timing import (
    StepBatch,
    StepTimer,
    batch_lines,
    batches_since,
    summarize_steps,
    timed_propose,
)


class FakeClock:
    """A GPU timeline: each recorded event takes the current time; `done` says what finished."""

    def __init__(self) -> None:
        self.now = 0.0
        self.done = float("inf")


class FakeEvent:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.at: float | None = None

    def record(self) -> None:
        self.at = self.clock.now

    def query(self) -> bool:
        return self.at is not None and self.at <= self.clock.done

    def elapsed_time(self, end: "FakeEvent") -> float:
        assert self.at is not None and end.at is not None
        return end.at - self.at


def timer(tmp_path: Path, clock: FakeClock, batch_steps: int = 100) -> StepTimer:
    return StepTimer(
        tmp_path / "t.jsonl",
        lambda: FakeEvent(clock),
        batch_steps=batch_steps,
        batch_seconds=1e9,
        clock=lambda: 0.0,
    )


def step(t: StepTimer, clock: FakeClock, propose_ms: float, rest_ms: float, mixed: bool) -> None:
    start = t.begin()
    clock.now += propose_ms
    t.end(start, mixed)
    clock.now += rest_ms


def test_steps_resolve_in_order_once_their_events_finish(tmp_path: Path) -> None:
    clock = FakeClock()
    t = timer(tmp_path, clock, batch_steps=3)
    clock.done = -1.0
    for _ in range(3):
        step(t, clock, 2.0, 8.0, mixed=False)
    assert batch_lines(t.path) == 0
    clock.done = float("inf")
    step(t, clock, 5.0, 5.0, mixed=True)
    (batch,) = batches_since(t.path, 0)
    assert batch.propose_ms == (2.0, 2.0, 2.0)
    assert batch.cycle_ms == (None, 10.0, 10.0)
    t.drain(block=True)
    t.flush()
    last = batches_since(t.path, 1)[0]
    assert last.propose_ms == (5.0,) and last.cycle_ms == (10.0,) and last.mixed == (True,)


def test_a_reset_cycle_drops_the_idle_gap(tmp_path: Path) -> None:
    clock = FakeClock()
    t = timer(tmp_path, clock)
    step(t, clock, 1.0, 1.0, mixed=False)
    t.reset_cycle()
    clock.now += 1000.0
    step(t, clock, 1.0, 1.0, mixed=False)
    t.flush()
    assert batches_since(t.path, 0)[0].cycle_ms == (None, None)


def test_old_steps_are_written_before_a_batch_fills(tmp_path: Path) -> None:
    clock, now = FakeClock(), [0.0]
    t = StepTimer(tmp_path / "t.jsonl", lambda: FakeEvent(clock), 100, 2.0, lambda: now[0])
    step(t, clock, 1.0, 1.0, mixed=False)
    now[0] = 3.0
    step(t, clock, 1.0, 1.0, mixed=False)
    assert batch_lines(t.path) == 1


def test_summary_pairs_each_step_with_its_own_cycle_and_skips_idle_gaps() -> None:
    # Steps (propose, own cycle): (1, 10), (2, 5000 idle), (3, 20), (4, 30), (6, unknown).
    batches = [
        StepBatch(propose_ms=(1.0, 2.0, 3.0), cycle_ms=(None, 10.0, 5000.0), mixed=(False,) * 3),
        StepBatch(propose_ms=(4.0, 6.0), cycle_ms=(20.0, 30.0), mixed=(True, False)),
    ]
    s = summarize_steps(batches, max_cycle_ms=1000.0)
    assert (s.steps, s.decode_steps) == (3, 2)
    assert s.propose_ms == 3.0 and s.cycle_ms == 20.0
    assert s.decode_propose_ms == 2.0 and s.decode_cycle_ms == 15.0
    assert s.propose_share == pytest.approx(8.0 / 60.0)
    assert s.dropped == 1


def test_an_empty_summary_writes_strict_json() -> None:
    import json

    from kestrel_vllm.plugin.step_timing import dump_summary

    line = dump_summary(summarize_steps([], max_cycle_ms=1000.0), band="short", repeat=0)
    assert "NaN" not in line
    row = json.loads(line)
    assert row["steps"] == 0 and row["propose_ms"] is None and row["band"] == "short"


def test_timer_rejects_an_empty_batch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="batch_steps"):
        StepTimer(tmp_path / "t.jsonl", lambda: FakeEvent(FakeClock()), batch_steps=0)


class Base:
    num_speculative_steps = 6

    def __init__(self) -> None:
        self.calls = 0

    def propose(self, input_batch: object, dummy_run: bool = False) -> int:
        self.calls += 1
        return self.calls


def test_timed_propose_times_real_steps_once_and_flags_prefill_runs(tmp_path: Path) -> None:
    clock = FakeClock()
    t = timer(tmp_path, clock)

    class Timed(Base):
        pass

    Timed.propose = timed_propose(Base.propose, get_timer=lambda: t)  # type: ignore[method-assign]

    class Outer(Timed):
        def propose(self, *args: object, **kwargs: object) -> int:
            return super().propose(*args, **kwargs)  # type: ignore[arg-type]

    Outer.propose = timed_propose(  # type: ignore[method-assign]
        Outer.propose, signature=__import__("inspect").signature(Base.propose), get_timer=lambda: t
    )
    s = Outer()
    decode = SimpleNamespace(num_reqs=2, num_scheduled_tokens=[7, 7, 99])
    prefill = SimpleNamespace(num_reqs=2, num_scheduled_tokens=[7, 90])
    assert s.propose(decode) == 1
    assert s.propose(prefill) == 2
    assert s.propose(decode, dummy_run=True) == 3
    t.flush()
    (batch,) = batches_since(t.path, 0)
    assert batch.mixed == (False, True)
    assert t.depth == 0
    assert Outer.propose.spec_dec_timed


def test_timed_propose_is_a_pass_through_when_timing_is_off() -> None:
    class Untimed(Base):
        pass

    Untimed.propose = timed_propose(Base.propose, get_timer=lambda: None)  # type: ignore[method-assign]
    assert Untimed().propose(object()) == 1


def test_timed_propose_skips_timing_without_an_input_batch(tmp_path: Path) -> None:
    t = timer(tmp_path, FakeClock())

    class Timed:
        num_speculative_steps = 6

        def propose(self, input_batch: object = None) -> int:
            return 7

    Timed.propose = timed_propose(Timed.propose, get_timer=lambda: t)  # type: ignore[method-assign]
    assert Timed().propose() == 7
    assert t.depth == 0
    t.flush()
    assert not t.path.exists() or not batches_since(t.path, 0)
