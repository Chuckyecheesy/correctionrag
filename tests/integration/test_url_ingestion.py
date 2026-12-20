"""URL source ingestion: snapshot -> local corpus -> verified, clickable citation (§8.4)."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import pytest

from config import AppConfig, load_preset
from graph.assembly import assemble_answer
from graph.claims import claim_fingerprint
from ingestion import url_source
from ingestion.pipeline import ingest_directory
from ingestion.records import ChildRecord, IngestStats, ParentRecord, Sparse
from ingestion.url_source import fetch_url
from models import (
    AtomicClaim,
    ExitReason,
    PEIDraftOutput,
    ScoredChild,
)
from state import RAGState
from verification.deterministic import gate_a

QUOTE = "Deleted records remain recoverable for 21 days before permanent removal."
PAGE = (
    "<html><body><h1>Records Retention Policy</h1><p>Policy overview.</p>"
    "<h2>Deleted records</h2><p>"
    + " ".join([QUOTE] * 40)
    + "</p></body></html>"
)
REQUESTED_URL = "http://docs.example.com/retention"
FINAL_URL = "https://docs.example.com/retention"


class WordCounter:
    def count(self, text: str) -> int:
        return len(text.split())


class FakeDense:
    def __init__(self, dim: int) -> None:
        self._dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (self._dim - 1) for _ in texts]


class FakeSparse:
    def configure_avg_len(self, avg_len: float) -> None:
        del avg_len

    def embed(self, texts: list[str]) -> list[Sparse]:
        return [Sparse(indices=[7], values=[1.0]) for _ in texts]

    def embed_queries(self, texts: list[str]) -> list[Sparse]:
        return self.embed(texts)


class MemoryIndexer:
    def __init__(self) -> None:
        self.parents: dict[str, ParentRecord] = {}
        self.children: dict[str, ChildRecord] = {}

    def ensure_collections(self) -> None:
        return None

    def recreate(self) -> None:
        self.parents.clear()
        self.children.clear()

    def upsert_children(self, records: list[ChildRecord]) -> None:
        for record in records:
            self.children[record.child.child_id] = record

    def upsert_parents(self, records: list[ParentRecord]) -> None:
        for record in records:
            self.parents[record.parent.parent_id] = record


class FakeHeaders:
    def get_content_charset(self) -> str:
        return "utf-8"


class FakeResponse:
    def __init__(self, body: bytes, url: str) -> None:
        self._body = body
        self._url = url
        self.headers = FakeHeaders()

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _ingest(tmp_path: Path, cfg: AppConfig) -> MemoryIndexer:
    indexer = MemoryIndexer()
    stats: IngestStats = ingest_directory(
        tmp_path,
        cfg,
        counter=WordCounter(),
        dense=FakeDense(cfg.models.embedder.dense_dim),
        sparse=FakeSparse(),
        indexer=indexer,
    )
    assert stats.documents == 1
    return indexer


def test_url_snapshot_is_verified_and_rendered_as_clickable_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_urlopen(request: object, timeout: float) -> FakeResponse:
        del request, timeout
        return FakeResponse(PAGE.encode("utf-8"), FINAL_URL)

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    cfg = load_preset("lite")

    snapshot = fetch_url(REQUESTED_URL, tmp_path)
    indexer = _ingest(tmp_path, cfg)

    assert snapshot.is_file()
    assert len(indexer.parents) == 1
    record = next(iter(indexer.parents.values()))
    parent = record.parent
    assert parent.source_url == FINAL_URL
    assert QUOTE in parent.text

    claim = AtomicClaim.model_validate(
        {
            "claim_id": "c01",
            "point": "Deleted records remain recoverable for 21 days.",
            "evidence": [{"parent_id": parent.parent_id, "exact_quote": QUOTE}],
            "interpretation": "The window sets the rollback period for accidental deletes.",
        }
    )
    gate = gate_a(claim, parent, cfg)
    assert gate.passed
    assert gate.quote_match == "EXACT"

    state = RAGState.model_validate(
        {
            "query": "What is the retention period for deleted records?",
            "band": "HIGH",
            "top_score": 0.9,
            "candidates": [
                ScoredChild(
                    child_id=next(iter(indexer.children.values())).child.child_id,
                    parent_id=parent.parent_id,
                    text=parent.text,
                    rerank_score=0.9,
                )
            ],
            "parents_by_id": {parent.parent_id: parent},
            "draft": PEIDraftOutput(claims=[claim]),
            "locked_claims": [claim],
            "gate_a": {claim_fingerprint(claim): gate},
        }
    )

    answer, reason = assemble_answer(state)

    assert reason is ExitReason.VERIFIED
    encoded = quote(QUOTE, safe="")
    assert (
        f"- [{parent.parent_id}] [Records Retention Policy]"
        f"({FINAL_URL}#:~:text={encoded})"
    ) in answer
    assert f"> {QUOTE}  (note 1)" in answer
    assert "1. Deleted records remain recoverable for 21 days." in answer
