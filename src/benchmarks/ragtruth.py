"""RAGTruth verifier-mode metrics (spec.md §18.1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field

from benchmarks.claims import claim_for, parent_for_context
from benchmarks.metrics import ratio, span_f1
from benchmarks.records import Verifier, best_sentence, load_jsonl
from models import StrictModel


class RAGTruthSpan(StrictModel):
    text: str = Field(min_length=1)
    label: Literal["hallucinated", "faithful"]
    implicit_true: bool = False


class RAGTruthRecord(StrictModel):
    id: str = Field(min_length=1)
    context: str = Field(min_length=1)
    question: str = ""
    spans: list[RAGTruthSpan] = Field(min_length=1)


@dataclass(frozen=True)
class RAGTruthMetrics:
    records: int
    spans: int
    evaluated: int
    schema_invalid: int
    hallucinated: int
    faithful: int
    implicit_true: int
    true_positives: int
    false_positives: int
    false_negatives: int
    hallucination_recall: float | None
    true_claim_acceptance: float | None
    span_precision: float | None
    span_f1: float | None
    implicit_true_acceptance: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def load_ragtruth(path: Path) -> list[RAGTruthRecord]:
    return load_jsonl(path, RAGTruthRecord)


def evaluate_ragtruth(
    records: Sequence[RAGTruthRecord], verify: Verifier
) -> RAGTruthMetrics:
    """Check every valid span; schema-invalid and implicit_true spans stay separate."""
    tp = fp = fn = 0
    hallucinated = faithful = implicit_true = implicit_accepted = 0
    span_count = schema_invalid = 0
    for record in records:
        parent = parent_for_context(record.context)
        for span in record.spans:
            span_count += 1
            quote = best_sentence(record.context, span.text)
            claim = claim_for(span.text, quote, parent.parent_id)
            if claim is None:
                schema_invalid += 1
                continue
            accepted = verify(claim, record.context)
            if span.label == "hallucinated":
                hallucinated += 1
                if accepted:
                    fn += 1
                else:
                    tp += 1
            elif span.implicit_true:
                implicit_true += 1
                if accepted:
                    implicit_accepted += 1
            else:
                faithful += 1
                if not accepted:
                    fp += 1
    faithful_accepted = faithful - fp
    recall = ratio(tp, tp + fn)
    precision = ratio(tp, tp + fp)
    return RAGTruthMetrics(
        records=len(records),
        spans=span_count,
        evaluated=span_count - schema_invalid,
        schema_invalid=schema_invalid,
        hallucinated=hallucinated,
        faithful=faithful,
        implicit_true=implicit_true,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        hallucination_recall=recall,
        true_claim_acceptance=ratio(faithful_accepted, faithful),
        span_precision=precision,
        span_f1=span_f1(recall, precision),
        implicit_true_acceptance=ratio(implicit_accepted, implicit_true),
    )
