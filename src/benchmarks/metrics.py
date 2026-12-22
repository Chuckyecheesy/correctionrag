"""Pure metric helpers for the benchmark suite (spec.md §18)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def ratio(numerator: int, denominator: int) -> float | None:
    """Return ``None`` for an undefined rate instead of reporting a fake zero."""
    if denominator == 0:
        return None
    return numerator / denominator


def span_f1(recall: float | None, precision: float | None) -> float | None:
    if recall is None or precision is None:
        return None
    if recall + precision == 0.0:
        return 0.0
    return 2.0 * recall * precision / (recall + precision)


def cohen_kappa(tp: int, tn: int, fp: int, fn: int) -> float:
    """Agreement corrected for chance over a binary confusion matrix."""
    total = tp + tn + fp + fn
    if total == 0:
        return 0.0
    observed = (tp + tn) / total
    expected = (
        ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total * total)
    )
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile for a non-empty sample."""
    if not values:
        raise ValueError("percentile needs at least one value")
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100.0 * len(ordered)))
    return ordered[rank - 1]
