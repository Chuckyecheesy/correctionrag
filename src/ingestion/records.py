"""Value objects crossing the ingestion/storage boundary (spec.md §8.3)."""

from __future__ import annotations

from dataclasses import dataclass

from models import ChildChunk, ParentChunk


@dataclass(frozen=True)
class Sparse:
    """A BM25 term-frequency vector; IDF is applied by Qdrant at query time."""

    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class ChildRecord:
    child: ChildChunk
    dense: list[float]
    sparse: Sparse


@dataclass(frozen=True)
class ParentRecord:
    parent: ParentChunk
    dense: list[float]


@dataclass(frozen=True)
class IngestStats:
    documents: int
    parents: int
    children: int
