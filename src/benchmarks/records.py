"""Benchmark record loading, deterministic sampling and verifier protocol."""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import ValidationError

from errors import PeiRagError
from models import AtomicClaim, StrictModel

T = TypeVar("T", bound=StrictModel)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9%$.,]+")


class Verifier(Protocol):
    """Return True when a schema-valid claim passes the verifier gates."""

    def __call__(self, claim: AtomicClaim, context: str) -> bool: ...


def load_jsonl(path: Path, model: type[T]) -> list[T]:
    """Parse a strict JSONL dataset and fail with the first bad line number."""
    if not path.exists():
        raise PeiRagError(f"benchmark dataset not found: {path}")
    if not path.is_file():
        raise PeiRagError(f"benchmark dataset is not a file: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise PeiRagError(f"cannot read benchmark dataset {path}: {exc}") from exc
    records: list[T] = []
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            records.append(model.model_validate_json(line))
        except ValidationError as exc:
            first = exc.errors()[0]
            location = ".".join(str(part) for part in first["loc"]) or "record"
            raise PeiRagError(
                f"{path}:{line_no}: invalid {location}: {first['msg']}"
            ) from exc
    if not records:
        raise PeiRagError(f"benchmark dataset has no records: {path}")
    return records


def sample_records(records: Sequence[T], limit: int | None, seed: int) -> list[T]:
    """Seeded subset, kept in dataset order so output is repeatable."""
    if limit is None:
        return list(records)
    if limit <= 0:
        raise PeiRagError("--limit must be positive")
    if limit >= len(records):
        return list(records)
    indices = sorted(random.Random(seed).sample(range(len(records)), limit))
    return [records[index] for index in indices]


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(text.strip()) if part.strip()]


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold()))


def best_sentence(context: str, target: str) -> str:
    """First sentence with the strongest lexical overlap; exact containment wins."""
    sentences = split_sentences(context)
    if not sentences:
        return context.strip()
    target_words = _words(target)
    target_norm = " ".join(target.casefold().split())
    best_index = 0
    best_score = -1.0
    for index, sentence in enumerate(sentences):
        sentence_norm = " ".join(sentence.casefold().split())
        if target_norm and target_norm in sentence_norm:
            score = 2.0
        elif target_words:
            score = len(target_words & _words(sentence)) / len(target_words)
        else:
            score = 0.0
        if score > best_score:
            best_index, best_score = index, score
    return sentences[best_index]
