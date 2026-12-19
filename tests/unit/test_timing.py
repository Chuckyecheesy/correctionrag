"""One clock for all telemetry durations: monotonic ``perf_counter`` milliseconds."""

from __future__ import annotations

import time

import pytest

import timing


def test_clock_scales_and_rounds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing, "perf_counter", lambda: 12.5)
    assert timing.clock_s() == 12.5
    assert timing.now_ms() == 12500.0

    readings = iter([10.0, 10.25])
    monkeypatch.setattr(timing, "perf_counter", lambda: next(readings))
    start = timing.clock_s()
    assert timing.ms_since(start) == 250.0

    readings = iter([100.0, 100.04])
    monkeypatch.setattr(timing, "perf_counter", lambda: next(readings))
    stamp = timing.now_ms()
    assert timing.ms_since_stamp(stamp) == 40.0


def test_ms_since_stamp_never_goes_negative(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing, "perf_counter", lambda: 99.0)
    assert timing.ms_since_stamp(100_000.0) == 0.0


def test_durations_ignore_a_wall_clock_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``time.time`` jump cannot skew a duration: only ``perf_counter`` is read."""
    readings = iter([50.0, 50.2])
    monkeypatch.setattr(timing, "perf_counter", lambda: next(readings))

    def wall_clock() -> float:
        raise AssertionError("timing must not read the wall clock")

    monkeypatch.setattr(time, "time", wall_clock)
    stamp = timing.now_ms()
    assert timing.ms_since_stamp(stamp) == 200.0
