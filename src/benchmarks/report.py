"""Target assessment and text formatting for benchmark reports (spec.md §18.4)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Target:
    metric: str
    target: float
    hard_fail_limit: float
    direction: Literal["min", "max"]

    def assess(self, metrics: Mapping[str, object]) -> dict[str, object]:
        raw = metrics.get(self.metric)
        if isinstance(raw, float):
            value: float | None = raw
        elif isinstance(raw, int) and not isinstance(raw, bool):
            value = float(raw)
        else:
            value = None
        if value is None:
            meets_target = False
            blocked = True
        elif self.direction == "min":
            meets_target = value >= self.target
            blocked = value < self.hard_fail_limit
        else:
            meets_target = value <= self.target
            blocked = value > self.hard_fail_limit
        return {
            "value": value,
            "target": self.target,
            "direction": self.direction,
            "hard_fail_limit": self.hard_fail_limit,
            "meets_target": meets_target,
            "blocked": blocked,
        }


RAGTRUTH_TARGETS: tuple[Target, ...] = (
    Target("hallucination_recall", 0.80, 0.70, "min"),
    Target("true_claim_acceptance", 0.75, 0.60, "min"),
)
RAGTRUTH_E2E_TARGETS: tuple[Target, ...] = (
    Target("ucr", 0.02, 0.05, "max"),
)
ANSWERABILITY_TARGETS: tuple[Target, ...] = (
    Target("over_refusal", 0.10, 0.20, "max"),
)
FAITHBENCH_TARGETS: tuple[Target, ...] = (
    Target("kappa", 0.60, 0.40, "min"),
)
LATENCY_TARGETS: tuple[Target, ...] = (
    Target("gate_a_p99_ms", 5.0, 20.0, "max"),
)


def assess_targets(
    metrics: Mapping[str, object], targets: tuple[Target, ...]
) -> tuple[dict[str, dict[str, object]], bool]:
    checks = {target.metric: target.assess(metrics) for target in targets}
    blocked = any(bool(check["blocked"]) for check in checks.values())
    return checks, blocked


def _format_value(value: object) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def format_report(report: Mapping[str, object]) -> str:
    lines: list[str] = []
    for key, value in report.items():
        if key in {"checks", "hard_fail"}:
            continue
        lines.append(f"{key}: {_format_value(value)}")
    lines.append("checks:")
    checks = report.get("checks")
    if isinstance(checks, Mapping):
        for name, raw_check in checks.items():
            if not isinstance(raw_check, Mapping):
                continue
            check = raw_check
            relation = ">=" if check["direction"] == "min" else "<="
            verdict = "PASS" if check["meets_target"] else "MISS"
            if check["blocked"]:
                verdict += " (BLOCKED)"
            lines.append(
                f"  {name}: {_format_value(check['value'])} "
                f"(target {relation} {check['target']}, "
                f"hard fail limit {check['hard_fail_limit']}) {verdict}"
            )
    lines.append(f"hard_fail: {_format_value(report.get('hard_fail'))}")
    return "\n".join(lines)
