"""Gate A latency measurement on a fixed batch (spec.md §18.4)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from benchmarks.metrics import percentile
from config import AppConfig
from models import AtomicClaim, ParentChunk
from verification.deterministic import gate_a

_SENTENCE_ONE = (
    "Revenue grew 21% in 2021 across every region while costs fell by 3 percent "
    "in the same period."
)
_SENTENCE_TWO = (
    "Margin improved by 3 points and cash flow rose by 12 percent in the fourth quarter."
)
_PARENT_TEXT = " ".join([_SENTENCE_ONE, _SENTENCE_TWO] * 25)
_QUOTES = (
    _SENTENCE_ONE,
    _SENTENCE_ONE.replace("every", "evry"),
    _SENTENCE_TWO,
    _SENTENCE_TWO.replace("fourth", "forth"),
)
_POINTS = (
    "Revenue grew 21% in 2021 across every region.",
    "Revenue grew 21% in 2021 across evry region.",
    "Margin improved by 3 points and cash flow rose by 12 percent.",
    "Margin improved by 3 points and cash flow rose by 12 percent in the forth quarter.",
)
_INTERPRETATION = "The source context directly supports this statement."


@dataclass(frozen=True)
class LatencyMetrics:
    repeats: int
    claims_per_batch: int
    gate_a_p50_ms: float
    gate_a_p95_ms: float
    gate_a_p99_ms: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _parent() -> ParentChunk:
    return ParentChunk(
        parent_id="p_000000000001",
        doc_id="d_0123456789ab",
        title="Latency fixture",
        heading_path=["Results"],
        text=_PARENT_TEXT,
        token_count=1500,
        ordinal=0,
    )


def _claims() -> list[AtomicClaim]:
    return [
        AtomicClaim.model_validate(
            {
                "claim_id": f"c{index:02d}",
                "point": point,
                "evidence": [{"parent_id": "p_000000000001", "exact_quote": quote}],
                "interpretation": _INTERPRETATION,
            }
        )
        for index, (point, quote) in enumerate(zip(_POINTS, _QUOTES, strict=True), 1)
    ]


def measure_gate_a_latency(
    cfg: AppConfig,
    *,
    repeats: int = 200,
    clock: Callable[[], float] | None = None,
) -> LatencyMetrics:
    """Time one batch of four claims; p99 compares with the 5 ms budget."""
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    # CPU time, like the Gate A contract test: it excludes scheduler preemption so repeated
    # runs on a shared machine stay comparable.
    tick = clock or time.process_time
    parent = _parent()
    claims = _claims()
    for claim in claims:  # warm the regex and fuzzy caches
        gate_a(claim, parent, cfg)
    samples: list[float] = []
    for _ in range(repeats):
        started = tick()
        for claim in claims:
            gate_a(claim, parent, cfg)
        samples.append((tick() - started) * 1000.0)
    return LatencyMetrics(
        repeats=repeats,
        claims_per_batch=len(claims),
        gate_a_p50_ms=percentile(samples, 50.0),
        gate_a_p95_ms=percentile(samples, 95.0),
        gate_a_p99_ms=percentile(samples, 99.0),
    )
