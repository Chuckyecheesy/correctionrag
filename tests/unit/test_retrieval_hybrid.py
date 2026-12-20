"""Hybrid retrieval: RRF translation, rerank once, window and parent expansion (§9)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from config import AppConfig, load_preset
from ingestion.records import Sparse
from models import ScoredChild
from retrieval import hybrid
from retrieval.hybrid import HybridRetriever, band_for, select_window

P1 = "p_000000000001"
P2 = "p_000000000002"
P3 = "p_000000000003"


class FakeDense:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class FakeSparse:
    def __init__(self) -> None:
        self.query_texts: list[str] = []

    def configure_avg_len(self, avg_len: float) -> None:
        del avg_len

    def embed(self, texts: list[str]) -> list[Sparse]:
        return [Sparse(indices=[1], values=[1.0]) for _ in texts]

    def embed_queries(self, texts: list[str]) -> list[Sparse]:
        self.query_texts = texts
        return [Sparse(indices=[1], values=[1.0]) for _ in texts]


class FakeReranker:
    def __init__(self, logits: list[float]) -> None:
        self.logits = logits
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs: list[tuple[str, str]], batch_size: int) -> list[float]:
        del batch_size
        self.pairs = pairs
        return self.logits


@dataclass
class FakePoint:
    payload: dict[str, Any]
    score: float


@dataclass
class FakeResponse:
    points: list[FakePoint]


@dataclass
class FakeRecord:
    payload: dict[str, Any]


def parent_payload(parent_id: str) -> dict[str, Any]:
    return {
        "parent_id": parent_id,
        "doc_id": "d_0123456789ab",
        "title": "Report",
        "heading_path": ["Results"],
        "text": "Revenue grew 21 percent in 2021 across every region.",
        "token_count": 20,
        "ordinal": 0,
    }


class FakeClient:
    def __init__(self) -> None:
        self.query_kwargs: dict[str, Any] = {}
        self.retrieved_ids: list[str] = []
        self.points = [
            FakePoint(
                {"child_id": "c_000000000001", "parent_id": P1, "text": "alpha"},
                0.030,
            ),
            FakePoint(
                {"child_id": "c_000000000002", "parent_id": P1, "text": "beta"},
                0.025,
            ),
            FakePoint(
                {"child_id": "c_000000000003", "parent_id": P2, "text": "gamma"},
                0.020,
            ),
            FakePoint(
                {"child_id": "c_000000000004", "parent_id": P3, "text": "delta"},
                0.010,
            ),
        ]

    def query_points(self, **kwargs: Any) -> FakeResponse:
        self.query_kwargs = kwargs
        return FakeResponse(points=self.points)

    def retrieve(self, **kwargs: Any) -> list[FakeRecord]:
        self.retrieved_ids = list(kwargs["ids"])
        return [FakeRecord(parent_payload(parent_id)) for parent_id in (P1, P2, P3)]


def make_retriever(
    cfg: AppConfig, logits: list[float]
) -> tuple[HybridRetriever, FakeClient, FakeSparse]:
    client = FakeClient()
    sparse = FakeSparse()
    return (
        HybridRetriever(
            cfg,
            client=client,
            dense=FakeDense(),
            sparse=sparse,
            reranker=FakeReranker(logits),
        ),
        client,
        sparse,
    )


def child(parent_id: str, score: float) -> ScoredChild:
    return ScoredChild(
        child_id=f"c_00000000000{len(parent_id)}",
        parent_id=parent_id,
        text="text",
        rerank_score=score,
    )


def test_bands_use_the_configured_floor_and_ceiling() -> None:
    cfg = load_preset("lite")

    assert band_for(cfg.gates.rerank_low, cfg) == "MID"
    assert band_for(cfg.gates.rerank_high, cfg) == "HIGH"
    assert band_for(cfg.gates.rerank_low - 0.01, cfg) == "HARD_LOW"


def test_window_is_relative_deduped_and_capped() -> None:
    cfg = load_preset("lite")
    candidates = [
        child(P1, 0.90),
        child(P1, 0.88),
        child(P2, 0.80),
        child(P3, 0.60),
    ]

    chosen = select_window(candidates, cfg)

    assert [item.parent_id for item in chosen] == [P1, P2]


def test_retriever_reloads_a_released_reranker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drafting drops the cross-encoder cache; a repair retrieval must get it back."""
    cfg = load_preset("lite")
    built: list[str] = []

    def fake_get_reranker(
        tag: str, max_length: int, device: str = "cpu", dtype: str = "float32"
    ) -> FakeReranker:
        del max_length, device, dtype
        built.append(tag)
        return FakeReranker([4.0, 3.0, 2.0, 0.0])

    monkeypatch.setattr(hybrid, "get_reranker", fake_get_reranker)
    retriever = HybridRetriever(
        cfg, client=FakeClient(), dense=FakeDense(), sparse=FakeSparse()
    )

    assert built == []  # nothing loads until a pass actually needs the reranker
    retriever.retrieve(["revenue growth 2021"])
    retriever.retrieve(["revenue growth 2021"])

    # One load per pass, because the production path holds no reference of its own.
    assert built == [cfg.models.reranker.tag, cfg.models.reranker.tag]


def test_retrieve_translates_rrf_and_expands_parents() -> None:
    cfg = load_preset("lite")
    retriever, client, sparse = make_retriever(cfg, [4.0, 3.0, 2.0, 0.0])

    result = retriever.retrieve(["revenue growth 2021"], ["revenue", "growth"])

    assert client.query_kwargs["query"].rrf.k == cfg.retrieval.rrf_k + 1
    assert sparse.query_texts == ["revenue growth 2021 revenue growth"]
    prefetch = client.query_kwargs["prefetch"]
    assert {item.using for item in prefetch} == {"dense", "sparse"}
    assert result.band == "HIGH"
    # 0.982 (alpha) and 0.953 (beta) are inside the 0.15 window, but share P1; gamma
    # at 0.881 is also inside it; delta at 0.5 is not.
    assert result.selected_parent_ids == [P1, P2]
    assert [parent.parent_id for parent in result.parents] == [P1, P2]
    assert len(client.retrieved_ids) == 2


def test_retrieve_preserves_parent_source_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_preset("lite")
    retriever, client, _ = make_retriever(cfg, [4.0, 3.0, 2.0, 0.0])
    url = "https://docs.example.com/retention"

    def retrieve(**kwargs: Any) -> list[FakeRecord]:
        del kwargs
        return [
            FakeRecord({**parent_payload(P1), "source_url": url}),
            FakeRecord(parent_payload(P2)),
        ]

    monkeypatch.setattr(client, "retrieve", retrieve)

    result = retriever.retrieve(["revenue growth 2021"])

    assert result.parents[0].source_url == url
    assert result.parents[1].source_url is None
