"""Repeatable evaluation metrics and the public benchmark API (spec.md §18).

External callers import from ``benchmarks`` instead of its internal modules::

    from benchmarks import convert_faithbench, format_report, run_eval, write_jsonl

Every public evaluator, record type, metric helper, target helper and converter is
re-exported here and listed in ``__all__``.
"""

from __future__ import annotations

from benchmarks.answer import build_answerer
from benchmarks.convert import (
    convert_faithbench,
    convert_ragtruth,
    write_jsonl,
)
from benchmarks.e2e import (
    AnswerabilityMetrics,
    AnswerabilityRecord,
    Answerer,
    AnswerResult,
    AuditedClaim,
    RAGTruthE2EMetrics,
    RAGTruthE2ERecord,
    evaluate_answerability,
    evaluate_ragtruth_e2e,
    load_answerability,
    load_ragtruth_e2e,
)
from benchmarks.faithbench import (
    FaithBenchMetrics,
    FaithBenchRecord,
    evaluate_faithbench,
    load_faithbench,
    normalize_context,
    summary_clauses,
)
from benchmarks.latency import LatencyMetrics, measure_gate_a_latency
from benchmarks.metrics import cohen_kappa, percentile, ratio, span_f1
from benchmarks.ragtruth import (
    RAGTruthMetrics,
    RAGTruthRecord,
    RAGTruthSpan,
    evaluate_ragtruth,
    load_ragtruth,
)
from benchmarks.records import Verifier, sample_records
from benchmarks.report import Target, assess_targets, format_report
from benchmarks.runner import run_eval
from benchmarks.verify import build_claim_verifier

__all__ = [
    "AnswerResult",
    "AnswerabilityMetrics",
    "AnswerabilityRecord",
    "Answerer",
    "AuditedClaim",
    "FaithBenchMetrics",
    "FaithBenchRecord",
    "LatencyMetrics",
    "RAGTruthE2EMetrics",
    "RAGTruthE2ERecord",
    "RAGTruthMetrics",
    "RAGTruthRecord",
    "RAGTruthSpan",
    "Target",
    "Verifier",
    "assess_targets",
    "build_answerer",
    "build_claim_verifier",
    "cohen_kappa",
    "convert_faithbench",
    "convert_ragtruth",
    "evaluate_answerability",
    "evaluate_faithbench",
    "evaluate_ragtruth",
    "evaluate_ragtruth_e2e",
    "format_report",
    "load_answerability",
    "load_faithbench",
    "load_ragtruth",
    "load_ragtruth_e2e",
    "measure_gate_a_latency",
    "normalize_context",
    "percentile",
    "ratio",
    "run_eval",
    "sample_records",
    "span_f1",
    "summary_clauses",
    "write_jsonl",
]
