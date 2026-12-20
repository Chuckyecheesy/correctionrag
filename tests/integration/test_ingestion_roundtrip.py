"""The real parser and chunker, fake encoders, an in-memory index (spec.md §8)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pytest

from config import AppConfig, load_preset
from errors import IngestionError
from ingestion.ids import point_id
from ingestion.pipeline import ingest_directory
from ingestion.records import ChildRecord, IngestStats, ParentRecord, Sparse

SENTENCE = "Revenue grew by ten percent in the region during the year."


class WordCounter:
    def count(self, text: str) -> int:
        return len(text.split())


class FakeDense:
    def __init__(self, dim: int) -> None:
        self._dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (self._dim - 1) for _ in texts]


class FakeSparse:
    def __init__(self) -> None:
        self.avg_len: float | None = None

    def configure_avg_len(self, avg_len: float) -> None:
        self.avg_len = avg_len

    def embed(self, texts: list[str]) -> list[Sparse]:
        return [Sparse(indices=[7], values=[1.0]) for _ in texts]

    def embed_queries(self, texts: list[str]) -> list[Sparse]:
        return self.embed(texts)


class MemoryIndexer:
    def __init__(self) -> None:
        self.parents: dict[str, ParentRecord] = {}
        self.children: dict[str, ChildRecord] = {}
        self.recreated = 0

    def ensure_collections(self) -> None:
        return None

    def upsert_children(self, records: list[ChildRecord]) -> None:
        for record in records:
            self.children[record.child.child_id] = record

    def upsert_parents(self, records: list[ParentRecord]) -> None:
        for record in records:
            self.parents[record.parent.parent_id] = record

    def delete_url_source(
        self,
        source_url: str,
        *,
        previous_source_urls: Iterable[str] = (),
        requested_url: str | None = None,
    ) -> None:
        del source_url, previous_source_urls, requested_url

    def recreate(self) -> None:
        self.parents.clear()
        self.children.clear()
        self.recreated += 1


def write_corpus(raw_dir: Path) -> None:
    (raw_dir / "report.md").write_text(
        "# Annual report\n\n## Results\n\n" + " ".join([SENTENCE] * 80) + "\n",
        encoding="utf-8",
    )
    (raw_dir / "notes.html").write_text(
        "<h1>Notes</h1><p>" + " ".join([SENTENCE] * 60) + "</p>",
        encoding="utf-8",
    )


def run_ingest(raw_dir: Path) -> tuple[MemoryIndexer, IngestStats, AppConfig]:
    cfg = load_preset("lite")
    indexer = MemoryIndexer()
    stats = ingest_directory(
        raw_dir,
        cfg,
        counter=WordCounter(),
        dense=FakeDense(cfg.models.embedder.dense_dim),
        sparse=FakeSparse(),
        indexer=indexer,
    )
    return indexer, stats, cfg


def test_ingestion_roundtrip_is_contained_and_idempotent(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    indexer, stats, _ = run_ingest(tmp_path)

    assert stats.parents == len(indexer.parents)
    assert stats.children == len(indexer.children)
    assert stats.children > 0

    point_ids = {str(point_id(child_id)) for child_id in indexer.children}
    assert len(point_ids) == len(indexer.children)

    for record in indexer.children.values():
        parent = indexer.parents[record.child.parent_id]
        assert record.child.text in parent.parent.text

    first_ids = set(indexer.children)
    _ = run_ingest(tmp_path)
    assert set(indexer.children) == first_ids, "re-ingesting must not duplicate points"


def test_measured_mean_child_length_configures_bm25(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    cfg = load_preset("lite")
    indexer = MemoryIndexer()
    sparse = FakeSparse()

    ingest_directory(
        tmp_path,
        cfg,
        counter=WordCounter(),
        dense=FakeDense(cfg.models.embedder.dense_dim),
        sparse=sparse,
        indexer=indexer,
    )

    mean = sum(record.child.token_count for record in indexer.children.values()) / len(
        indexer.children
    )
    assert sparse.avg_len == pytest.approx(mean)


def test_wipe_requires_explicit_confirmation(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    cfg = load_preset("lite")
    indexer = MemoryIndexer()

    with pytest.raises(IngestionError, match="requires --yes"):
        ingest_directory(
            tmp_path,
            cfg,
            counter=WordCounter(),
            dense=FakeDense(cfg.models.embedder.dense_dim),
            sparse=FakeSparse(),
            indexer=indexer,
            wipe=True,
        )

    assert indexer.recreated == 0
