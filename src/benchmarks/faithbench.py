"""FaithBench claim-level agreement metrics (spec.md §18.3)."""

from __future__ import annotations

import re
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


_OPENERS = re.compile(
    r"^(?:(?:based (?:solely )?on [^:\n]*?(?:passage|text|source|information)"
    r"[^:\n]*?),\s*)?here(?:'s| is) (?:a )?concise summary[^:\n]*:\s*",
    re.IGNORECASE,
)
_ATTRIBUTION = re.compile(
    r"^(?:the|this) (?:passage|text|article|source|summary|information|context)\s+"
    r"(?:states|mentions|describes|contains|provides|indicates|notes|says|"
    r"explains|highlights|shows|reports)\s+(?:that\s+)?",
    re.IGNORECASE,
)
_META = re.compile(
    r"(?:"
    r"concise summary|"
    r"the information provided .* (?:incorrect|misleading)|"
    r"the correct information should be|"
    r"(?:the|this) (?:passage|text|source) (?:does not|doesn't)\b|"
    r"^(?:multiple|several|separate) "
    r"(?:individuals|entities|people|films|movies|actresses|actors)\b|"
    r"^there (?:are|were) (?:two|three|multiple|several)\b|"
    r"^this (?:means|suggests|indicates) that\b|"
    r"\b(?:two|three) (?:different |separate )?"
    r"(?:films|movies|individuals|entities|actresses|actors)\b|"
    r"\bused for (?:two|three) different\b|"
    r"^\(?\s*note:\s|"
    r"^this has been corrected in the summary\b|"
    r"^this information was added in the original prompt\b|"
    r"^there is no (?:passage|additional context)\b|"
    r"^you asked me to summarize\b|"
    r":\s*\n\s*(?:\(?\d+[.)]|[-*•])\s*$"
    r")",
    re.IGNORECASE,
)
_COMPOUND = re.compile(
    r";\s*|"
    r",\s+(?:and|but)\s+|"
    r"\s+(?:and|but)\s+(?=(?:the|a|an|this|that|these|those|it|they|he|she|"
    r"there|police|his|her|its|their)\b)|"
    r"\s+(?:and|but)\s+(?=[^,;]{1,50}?\b"
    r"(?:is|are|was|were|has|have|had|can|will|would|does|do|did)\b)",
    re.IGNORECASE,
)
_ORDINAL = re.compile(
    r"^(?:the\s+)?(?:first|second|other)(?:\s+one)?\s+(?:is\s+)?",
    re.IGNORECASE,
)
_TOPIC = re.compile(r"^([A-Z][\w'.-]*(?:\s+[A-Z][\w'.-]*){0,3})\s+is\s+")
_NOT_TOPICS = frozenset(
    {"the", "a", "an", "this", "that", "it", "they", "he", "she", "there"}
)


def normalize_context(text: str) -> str:
    """Undo FaithBench's tokenized spacing so quotes match readable prose."""
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"``\s*(.*?)\s*''", r'"\1"', text)
    text = re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"\s+([.,;:!?%\])])", r"\1", text)
    return re.sub(r"([$€£])\s+", r"\1", text)


def _clean_sentence(sentence: str) -> str:
    sentence = _ATTRIBUTION.sub("", sentence).strip()
    sentence = re.sub(
        r"^(?:additionally|furthermore|moreover|however),?\s+",
        "",
        sentence,
        flags=re.IGNORECASE,
    ).strip()
    sentence = re.sub(
        r",?\s+on the other hand,?\s+", " ", sentence, flags=re.IGNORECASE
    ).strip()
    return re.sub(
        r"^the (?:first|second|other),\s+", "", sentence, flags=re.IGNORECASE
    ).strip()


def summary_clauses(summary: str) -> list[str]:
    """Turn a FaithBench summary into standalone clauses for scoring.

    Removes summary boilerplate and meta commentary, resolves ordinal openings
    against the last subject or quoted title, and splits compound sentences.
    """
    text = _OPENERS.sub("", summary.strip())
    clauses: list[str] = []
    topic: str | None = None
    for raw in split_sentences(text) or [text]:
        sentence = _clean_sentence(raw)
        if not sentence:
            continue
        subject = _TOPIC.match(sentence)
        if subject and subject.group(1).casefold() not in _NOT_TOPICS:
            topic = subject.group(1)
        if _META.search(sentence) or re.search(
            r"\bthe passage\b", sentence, re.IGNORECASE
        ):
            title = re.search(r'titled\s+"?([^".\n]+)"?', sentence, re.IGNORECASE)
            if title:
                topic = title.group(1).strip()
            continue
        for clause in _COMPOUND.split(sentence):
            cleaned = clause.strip(" ,;-")
            if not cleaned:
                continue
            if topic and _ORDINAL.match(cleaned):
                cleaned = _ORDINAL.sub(f"{topic} is ", cleaned, count=1)
            clauses.append(cleaned)
    return clauses


def load_faithbench(path: Path) -> list[FaithBenchRecord]:
    return load_jsonl(path, FaithBenchRecord)


def evaluate_faithbench(
    records: Sequence[FaithBenchRecord], verify: Verifier
) -> FaithBenchMetrics:
    """A summary is faithful only when every valid mapped clause is accepted."""
    tp = tn = fp = fn = 0
    sentence_count = schema_invalid = classified = 0
    human_faithful = predicted_faithful = 0
    for record in records:
        context = normalize_context(record.context)
        parent = parent_for_context(context)
        valid = 0
        accepted = 0
        for clause in summary_clauses(record.summary):
            sentence_count += 1
            quote = best_sentence(context, clause)
            claim = claim_for(clause, quote, parent.parent_id)
            if claim is None:
                schema_invalid += 1
                continue
            valid += 1
            if verify(claim, context):
                accepted += 1
        if valid == 0:
            continue
        classified += 1
        predicted = accepted == valid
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
