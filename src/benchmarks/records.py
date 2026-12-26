"""Benchmark record loading, deterministic sampling and verifier protocol."""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import ValidationError

from constants import MAX_QUOTE_CHARS
from errors import PeiRagError
from models import AtomicClaim, StrictModel

T = TypeVar("T", bound=StrictModel)

_SENTENCE_SPLIT = re.compile(r"[.!?][\"'\u201d\u2019)\]]*(?=\s|$)")
_WORD = re.compile(r"[a-z0-9%$.,]+")
_ABBREVIATIONS = frozenset(
    {
        "mr", "mrs", "ms", "dr", "jr", "sr", "st", "vs", "etc", "inc", "ltd",
        "co", "no", "gen", "col", "lt", "sgt", "capt", "prof", "rev",
    }
)
_PREFIX_ABBREVIATIONS = frozenset(
    {"mr", "mrs", "ms", "dr", "st", "no", "gen", "col", "lt", "sgt", "capt", "prof", "rev"}
)
# Common words that begin a new sentence, so initials before them still split.
_SENTENCE_STARTERS = frozenset(
    {
        "a", "according", "after", "also", "an", "and", "another", "as", "at",
        "based", "before", "both", "but", "despite", "during", "following", "for",
        "he", "her", "here", "his", "however", "in", "it", "its", "many", "meanwhile",
        "moreover", "most", "no", "none", "on", "one", "or", "other", "she", "some",
        "such", "that", "the", "their", "then", "there", "these", "they", "this", "those",
        "thus", "two", "when", "while",
    }
)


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


def _initial_continuation(prefix: str, next_word: str) -> bool:
    """True when a dotted token before a period is an abbreviation, not a sentence end."""
    token = prefix.rsplit(None, 1)[-1][:-1]
    if token.casefold() in _PREFIX_ABBREVIATIONS:
        return True
    if next_word.casefold() in _SENTENCE_STARTERS:
        return False
    if token.casefold() in _ABBREVIATIONS:
        return True
    return re.fullmatch(r"(?:[A-Za-z]\.)*[A-Za-z]", token) is not None


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation, keeping initials and titles with the sentence."""
    stripped = text.strip()
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_SPLIT.finditer(stripped):
        end = match.end()
        prefix = stripped[start:end]
        rest = stripped[end:].lstrip()
        next_word = rest.split(None, 1)[0] if rest else ""
        punct_end = match.start() + 1
        if stripped[match.start()] == "." and _initial_continuation(
            stripped[start:punct_end], next_word
        ):
            continue
        piece = prefix.strip()
        if piece:
            sentences.append(piece)
        start = end
    tail = stripped[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold()))


def _sentence_scores(
    sentences: list[str], target: str
) -> tuple[list[float], list[float]]:
    """Lexical overlap scores and raw token scores, exact containment first."""
    target_words = _words(target)
    target_norm = " ".join(target.casefold().split())
    raw: list[float] = []
    for sentence in sentences:
        if target_words:
            raw.append(len(target_words & _words(sentence)) / len(target_words))
        else:
            raw.append(0.0)
    scores: list[float] = []
    for sentence, overlap in zip(sentences, raw, strict=True):
        sentence_norm = " ".join(sentence.casefold().split())
        scores.append(2.0 if target_norm and target_norm in sentence_norm else overlap)
    return scores, raw


def best_sentence(context: str, target: str) -> str:
    """First sentence with the strongest lexical overlap; exact containment wins."""
    sentences = split_sentences(context)
    if not sentences:
        return context.strip()
    scores, _ = _sentence_scores(sentences, target)
    best_index = max(range(len(sentences)), key=lambda index: (scores[index], -index))
    return sentences[best_index]


def best_sentence_window(
    context: str,
    target: str,
    max_chars: int = MAX_QUOTE_CHARS,
    max_sentences: int = 2,
) -> str | None:
    """Best contiguous span of up to ``max_sentences`` sentences within ``max_chars``.

    The span with the most target-word overlap wins; exact containment wins first.
    Ties pick the span whose sentences cover more target words, then the shorter
    span, then the earlier one. Returns None when no span of two or more sentences
    fits within ``max_chars``.
    """
    sentences = split_sentences(context)
    if len(sentences) < 2:
        return None
    _, raw = _sentence_scores(sentences, target)
    target_words = _words(target)
    target_norm = " ".join(target.casefold().split())

    best: tuple[float, float, int, int, str] | None = None
    for first in range(len(sentences)):
        for last in range(first + 2, min(len(sentences), first + max_sentences) + 1):
            span = " ".join(sentences[first:last])
            if len(span) > max_chars:
                break
            if target_words:
                score = len(target_words & _words(span)) / len(target_words)
            else:
                score = 0.0
            span_norm = " ".join(span.casefold().split())
            if target_norm and target_norm in span_norm:
                score = 2.0
            extra = sum(raw[first:last])
            key = (score, extra, -(last - first), -first, span)
            if best is None or key > best:
                best = key
    if best is None:
        return None
    return best[4]
