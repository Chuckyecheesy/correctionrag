"""Parents and children with sentence-aligned, containment-safe windows (spec.md §8.2).

Parents are ``chunking.parent_tokens`` with no overlap and never cross a section. Children
are ``chunking.child_tokens`` with ``chunking.child_overlap`` and never cross a parent.
Both are built from whole sentences, so a boundary can only fall between sentences: a
parent is allowed to run past its token target rather than split one, and every child is
literally a slice of its parent.

Token counts come from an injected ``TokenCounter`` (``bge-m3`` in production). Tests use
a word counter, so the roundtrip suite runs without transformers.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

from config import AppConfig
from errors import IngestionError
from models import ChildChunk, Document, ParentChunk

MIN_PARENT_TOKENS = 40
"""Shorter parents are dropped: too little context for an atomic claim (spec.md §8.2)."""

MIN_CHILD_TOKENS = 20
"""Shorter children are dropped: too little text to embed or rerank."""

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

logger = logging.getLogger(__name__)


class TokenCounter(Protocol):
    """Counts tokens the same way the embedder's tokenizer does."""

    def count(self, text: str) -> int: ...


class BgeTokenCounter:
    """``bge-m3`` tokenizer count. Loaded lazily; no model inference, tokenizer only."""

    def __init__(self, tag: str) -> None:
        self._tag = tag
        self._tokenizer: Any | None = None

    def _load(self) -> Any:
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:  # pragma: no cover - dependency is in pyproject
                raise IngestionError(
                    "token counting needs transformers; install it with: "
                    "pip install transformers"
                ) from exc
            self._tokenizer = AutoTokenizer.from_pretrained(self._tag)
        return self._tokenizer

    def count(self, text: str) -> int:
        encoded = self._load().encode(text, add_special_tokens=False)
        return len(encoded)


@dataclass(frozen=True)
class Span:
    text: str
    token_count: int


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation followed by whitespace, preserving no whitespace."""
    return [part.strip() for part in SENTENCE_SPLIT_RE.split(text) if part.strip()]


def _sha12(material: str) -> str:
    return hashlib.sha1(material.encode("utf-8")).hexdigest()[:12]


def _split_oversized(
    sentence: str, counter: TokenCounter, target: int
) -> list[str]:
    """Break a single sentence that exceeds ``target`` at word boundaries.

    Tables, lists and PDF exports often contain a long run with no sentence punctuation.
    Without this fallback the whole run becomes one parent and one child, which violates
    the child target and can overflow the drafter prompt (§8.2's sentence rule still holds
    for every sentence that fits).
    """
    logger.warning(
        "sentence of %d tokens exceeds the %d-token target; splitting at word boundaries",
        counter.count(sentence),
        target,
    )
    pieces: list[str] = []
    current: list[str] = []
    count = 0
    for word in sentence.split():
        word_tokens = counter.count(word)
        if current and count + word_tokens > target:
            pieces.append(" ".join(current))
            current = []
            count = 0
        current.append(word)
        count += word_tokens
    if current:
        pieces.append(" ".join(current))
    return pieces


def _prepare(
    sentences: list[str], counter: TokenCounter, target: int
) -> list[str]:
    prepared: list[str] = []
    for sentence in sentences:
        if counter.count(sentence) > target:
            prepared.extend(_split_oversized(sentence, counter, target))
        else:
            prepared.append(sentence)
    return prepared


def _windows(
    sentences: list[str], counter: TokenCounter, target: int, overlap: int
) -> list[Span]:
    sentences = _prepare(sentences, counter, target)
    spans: list[Span] = []
    start = 0
    while start < len(sentences):
        end = start
        count = 0
        while end < len(sentences):
            sentence_tokens = counter.count(sentences[end])
            if count > 0 and count + sentence_tokens > target:
                break
            count += sentence_tokens
            end += 1

        text = " ".join(sentences[start:end])
        spans.append(Span(text=text, token_count=counter.count(text)))
        if end >= len(sentences):
            break

        if overlap <= 0:
            start = end
            continue

        tail = 0
        candidate = end
        while candidate - 1 > start and tail < overlap:
            candidate -= 1
            tail += counter.count(sentences[candidate])
        # Always advance, or a single long sentence would loop forever.
        start = candidate if candidate > start else start + 1
    return spans


def build_parents(
    document: Document, counter: TokenCounter, cfg: AppConfig
) -> list[ParentChunk]:
    parents: list[ParentChunk] = []
    for section in document.sections:
        sentences = split_sentences(re.sub(r"\s+", " ", section.text).strip())
        for span in _windows(sentences, counter, cfg.chunking.parent_tokens, 0):
            if span.token_count < MIN_PARENT_TOKENS:
                continue
            ordinal = len(parents)
            parent_id = "p_" + _sha12(
                f"{document.doc_id}|{' / '.join(section.heading_path)}|"
                f"{ordinal}|{span.text}"
            )
            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    doc_id=document.doc_id,
                    title=document.title,
                    heading_path=list(section.heading_path),
                    text=span.text,
                    token_count=span.token_count,
                    ordinal=ordinal,
                    source_url=document.source_url,
                    requested_url=document.requested_url,
                )
            )
    return parents


def build_children(
    parent: ParentChunk, counter: TokenCounter, cfg: AppConfig
) -> list[ChildChunk]:
    sentences = split_sentences(parent.text)
    children: list[ChildChunk] = []
    for span in _windows(
        sentences, counter, cfg.chunking.child_tokens, cfg.chunking.child_overlap
    ):
        if span.token_count < MIN_CHILD_TOKENS:
            continue
        ordinal = len(children)
        children.append(
            ChildChunk(
                child_id="c_" + _sha12(f"{parent.parent_id}|{ordinal}"),
                parent_id=parent.parent_id,
                doc_id=parent.doc_id,
                text=span.text,
                token_count=span.token_count,
                ordinal=ordinal,
            )
        )
    return children


def chunk_document(
    document: Document, counter: TokenCounter, cfg: AppConfig
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    parents = build_parents(document, counter, cfg)
    children = [child for parent in parents for child in build_children(parent, counter, cfg)]
    return parents, children
