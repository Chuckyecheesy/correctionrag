"""Benchmark command runner: dataset loading, sampling, metrics and targets."""

from __future__ import annotations

from pathlib import Path

from benchmarks import faithbench, latency, ragtruth
from benchmarks.records import Verifier, sample_records
from benchmarks.report import (
    FAITHBENCH_TARGETS,
    LATENCY_TARGETS,
    RAGTRUTH_TARGETS,
    Target,
    assess_targets,
)
from benchmarks.verify import build_claim_verifier
from config import load_preset
from errors import PeiRagError

_DATASETS = ("ragtruth", "faithbench", "latency")


def run_eval(
    dataset: str,
    *,
    preset: str = "lite",
    data: Path | None = None,
    limit: int | None = None,
    seed: int | None = None,
    verifier: Verifier | None = None,
) -> dict[str, object]:
    if dataset not in _DATASETS:
        raise PeiRagError(f"unknown dataset {dataset!r}")
    if dataset == "latency" and data is not None:
        raise PeiRagError("latency eval does not use --data")
    cfg = load_preset(preset)
    chosen_seed = cfg.models.seed if seed is None else seed
    path: Path | None = None
    targets: tuple[Target, ...]

    if dataset == "latency":
        repeats = 200 if limit is None else limit
        try:
            values = latency.measure_gate_a_latency(cfg, repeats=repeats).as_dict()
        except ValueError as exc:
            raise PeiRagError(str(exc)) from exc
        targets = LATENCY_TARGETS
    else:
        path = data if data is not None else Path("data/benchmarks") / f"{dataset}.jsonl"
        verify = verifier if verifier is not None else build_claim_verifier(cfg)
        if dataset == "ragtruth":
            rag_records = sample_records(ragtruth.load_ragtruth(path), limit, chosen_seed)
            values = ragtruth.evaluate_ragtruth(rag_records, verify).as_dict()
            targets = RAGTRUTH_TARGETS
        else:
            records = sample_records(faithbench.load_faithbench(path), limit, chosen_seed)
            values = faithbench.evaluate_faithbench(records, verify).as_dict()
            targets = FAITHBENCH_TARGETS

    checks, blocked = assess_targets(values, targets)
    return {
        "dataset": dataset,
        "preset": cfg.preset,
        "data": str(path) if path is not None else None,
        "seed": chosen_seed,
        "limit": limit,
        **values,
        "checks": checks,
        "hard_fail": blocked,
    }
