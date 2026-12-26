"""End-to-end answer metrics: RAGTruth audit scoring and answerability (spec.md §18.2)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Protocol

from pydantic import Field

from benchmarks.metrics import ratio
from benchmarks.records import load_jsonl
from models import StrictModel


class AuditedClaim(StrictModel):
    """One emitted claim with a human support verdict for RAGTruth end-to-end scoring."""

    text: str = Field(min_length=1)
    supported: bool


class RAGTruthE2ERecord(StrictModel):
    """One RAGTruth QA item after the engine run and human audit (spec.md §18.2)."""

    id: str = Field(min_length=1)
    context: str = Field(min_length=1)
    question: str = Field(min_length=1)
    claims: list[AuditedClaim] = Field(default_factory=list)


@dataclass(frozen=True)
class RAGTruthE2EMetrics:
    questions: int
    answered: int
    claims: int
    supported: int
    unsupported: int
    ucr: float | None
    coverage: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class AnswerabilityRecord(StrictModel):
    """One answerable question and the facts a useful answer must contain."""

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_facts: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)


class AnswerResult(StrictModel):
    """The verified claims emitted for one question, or an empty list on refusal."""

    exit_reason: str = ""
    claims: list[str] = Field(default_factory=list)


class Answerer(Protocol):
    """Return the verified claim text for a question; empty means refused."""

    def __call__(self, question: str) -> AnswerResult: ...


@dataclass(frozen=True)
class AnswerabilityMetrics:
    questions: int
    answered: int
    refused: int
    coverage: float | None
    over_refusal: float | None
    expected_facts: int
    expected_facts_matched: int
    expected_fact_recall: float | None
    useful_answers: int
    useful_answer_rate: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def load_ragtruth_e2e(path: Path) -> list[RAGTruthE2ERecord]:
    return load_jsonl(path, RAGTruthE2ERecord)


def load_answerability(path: Path) -> list[AnswerabilityRecord]:
    return load_jsonl(path, AnswerabilityRecord)


def evaluate_ragtruth_e2e(
    records: Sequence[RAGTruthE2ERecord],
) -> RAGTruthE2EMetrics:
    """Score human-audited emitted claims: UCR and coverage (spec.md §18.2)."""
    questions = len(records)
    answered = sum(1 for record in records if record.claims)
    claims = sum(len(record.claims) for record in records)
    supported = sum(
        1 for record in records for claim in record.claims if claim.supported
    )
    unsupported = claims - supported
    return RAGTruthE2EMetrics(
        questions=questions,
        answered=answered,
        claims=claims,
        supported=supported,
        unsupported=unsupported,
        ucr=ratio(unsupported, claims),
        coverage=ratio(answered, questions),
    )


def _normalize_fact(text: str) -> str:
    """Case-fold and collapse punctuation so a fact matches normal answer wording."""
    return " ".join(re.sub(r"[^a-z0-9$%]+", " ", text.casefold()).split())


def _claims_contain(fact: str, claims: Sequence[str]) -> bool:
    needle = _normalize_fact(fact)
    if not needle:
        return False
    return any(needle in _normalize_fact(claim) for claim in claims)


def evaluate_answerability(
    records: Sequence[AnswerabilityRecord],
    answerer: Answerer,
) -> AnswerabilityMetrics:
    """Measure coverage, over-refusal and expected-fact usefulness on answerable QA."""
    questions = len(records)
    answered = 0
    expected_facts = 0
    expected_facts_matched = 0
    useful_answers = 0
    for record in records:
        result = answerer(record.question)
        if result.claims:
            answered += 1
        matched = sum(
            1
            for fact in record.expected_facts
            if _claims_contain(fact, result.claims)
        )
        expected_facts += len(record.expected_facts)
        expected_facts_matched += matched
        if matched == len(record.expected_facts):
            useful_answers += 1
    refused = questions - answered
    return AnswerabilityMetrics(
        questions=questions,
        answered=answered,
        refused=refused,
        coverage=ratio(answered, questions),
        over_refusal=ratio(refused, questions),
        expected_facts=expected_facts,
        expected_facts_matched=expected_facts_matched,
        expected_fact_recall=ratio(expected_facts_matched, expected_facts),
        useful_answers=useful_answers,
        useful_answer_rate=ratio(useful_answers, questions),
    )
