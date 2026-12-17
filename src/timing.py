"""The engine's one clock: monotonic milliseconds for every telemetry duration.

``time.perf_counter`` never steps backwards when the wall clock is adjusted, so a duration
measured with it cannot skew or go negative. ``request_started_ms`` and ``total_ms`` share
this clock, as do every ``TraceEvent.elapsed_ms`` and every ``gate_*_ms``/``retrieval_ms``.
"""

from __future__ import annotations

from time import perf_counter


def clock_s() -> float:
    """Seconds on the monotonic clock; every timed phase starts from this reading."""
    return perf_counter()


def now_ms() -> float:
    """Monotonic clock reading in milliseconds; the stamp ``total_ms`` starts from."""
    return perf_counter() * 1000.0


def ms_since(start: float) -> float:
    """Milliseconds since a ``perf_counter()`` reading, rounded to the microsecond."""
    return round((perf_counter() - start) * 1000.0, 3)


def ms_since_stamp(stamp_ms: float) -> float:
    """Monotonic milliseconds since an earlier ``now_ms()`` stamp; never negative."""
    return round(max(perf_counter() * 1000.0 - stamp_ms, 0.0), 3)
