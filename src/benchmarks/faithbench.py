"""FaithBench claim-level agreement metrics (spec.md §18.3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field

from benchmarks.claims import claim_for, parent_for_context
from benchmarks.metrics import cohen_kappa, ratio
from benchmarks.records import Verifier, best_sentence, load_jsonl, split_sentences
from models import StrictModel


class FaithBenchRecord(StrictModel):
    id: str = Field(min_length=1)
    context: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    label: Literal["faithful", "unfaithful"]


@dataclass(frozen=True)
class FaithBenchMetrics:
    records: int
    classified: int
    unclassified: int
    sentences: int
    schema_invalid: int
    human_faithful: int
    predicted_faithful: int
    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int
    agreement: float | None
    kappa: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def load_faithbench(path: Path) -> list[FaithBenchRecord]:
    return load_jsonl(path, FaithBenchRecord)


def evaluate_faithbench(
    records: Sequence[FaithBenchRecord], verify: Verifier
) -> FaithBenchMetrics:
    """Majority vote over valid summary sentences; invalid sentences are separate."""
    tp = tn = fp = fn = 0
    sentence_count = schema_invalid = classified = 0
    human_faithful = predicted_faithful = 0
    for record in records:
        parent = parent_for_context(record.context)
        sentences = split_sentences(record.summary) or [record.summary]
        valid = 0
        accepted = 0
        for sentence in sentences:
            sentence_count += 1
            quote = best_sentence(record.context, sentence)
            claim = claim_for(sentence, quote, parent.parent_id)
            if claim is None:
                schema_invalid += 1
                continue
            valid += 1
            if verify(claim, record.context):
                accepted += 1
        if valid == 0:
            continue
        classified += 1
        predicted = accepted * 2 > valid
        human = record.label == "faithful"
        if predicted:
            predicted_faithful += 1
        if human:
            human_faithful += 1
        if predicted and human:
            tp += 1
        elif predicted and not human:
            fp += 1
        elif not predicted and human:
            fn += 1
        else:
            tn += 1
    return FaithBenchMetrics(
        records=len(records),
        classified=classified,
        unclassified=len(records) - classified,
        sentences=sentence_count,
        schema_invalid=schema_invalid,
        human_faithful=human_faithful,
        predicted_faithful=predicted_faithful,
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        agreement=ratio(tp + tn, classified),
        kappa=cohen_kappa(tp, tn, fp, fn) if classified else None,
    )
