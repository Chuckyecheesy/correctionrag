"""Wiring between ``src/retrieval``, Qdrant and the routing bands (spec.md §8.3, §9.1, §9.2).

These are the checks that the RAG research pass showed were missing: each one asserts the
parameter actually reaches the library, not that a helper computes a number. They run
without torch — the Qdrant tests use embedded mode with hand-made vectors, so no embedding
model is loaded, no download happens and nothing touches the network.
"""

from __future__ import annotations

import sys
import types
import uuid

import pytest
from qdrant_client import QdrantClient, models

from config import load_preset
from ingestion.ids import point_id
from retrieval import rerank
from retrieval.fusion import SPARSE_MODIFIER, qdrant_rrf_k
from retrieval.rerank import sigmoid_once

COLLECTION = "wiring"
DENSE_CONFIG = {"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)}


def _sparse_config() -> dict[str, models.SparseVectorParams]:
    return {
        "sparse": models.SparseVectorParams(modifier=models.Modifier(SPARSE_MODIFIER))
    }


@pytest.fixture
def client() -> QdrantClient:
    return QdrantClient(":memory:")


def _rrf_score(client: QdrantClient, k: int, logical_id: str) -> float:
    """Score of one point when it appears in only the dense prefetch, at rank 1."""
    prefetch = [
        models.Prefetch(query=[1.0, 0.0], using="dense", limit=8),
        models.Prefetch(
            query=models.SparseVector(indices=[1], values=[1.0]), using="sparse", limit=8
        ),
    ]
    response = client.query_points(
        COLLECTION,
        prefetch=prefetch,
        query=models.RrfQuery(rrf=models.Rrf(k=k)),
        limit=8,
    )
    scores = {str(point.id): point.score for point in response.points}
    return scores[str(point_id(logical_id))]


# ------------------------------------------------------------------------ RRF constant (R6)


def test_rrf_constant_is_translated_to_qdrants_zero_based_ranks() -> None:
    cfg = load_preset("lite")

    # 60 is the paper's 1-based constant; Qdrant's position is 0-based, so k must be 61.
    assert qdrant_rrf_k(cfg.retrieval.rrf_k) == 61
    assert qdrant_rrf_k(1) == 2

    with pytest.raises(ValueError):
        qdrant_rrf_k(0)


def test_fusion_query_carries_no_k_so_rrf_query_is_required() -> None:
    """The defect this guards: ``FusionQuery(Fusion.RRF)`` silently uses Qdrant's k=2."""
    assert "k" not in models.FusionQuery.model_fields
    assert "k" in models.Rrf.model_fields
    assert "rrf" in models.RrfQuery.model_fields


def test_qdrant_honours_the_translated_k(client: QdrantClient) -> None:
    """A point ranked first in exactly one list scores ``1 / k``; k=2 and k=61 must differ."""
    client.create_collection(
        COLLECTION, vectors_config=DENSE_CONFIG, sparse_vectors_config=_sparse_config()
    )
    points = [
        # A carries no sparse vector at all: a zero-valued sparse entry would still be
        # ranked in the sparse list and add a second RRF term.
        models.PointStruct(id=point_id("A"), vector={"dense": [1.0, 0.0]})
    ]
    # Fillers outrank A through the sparse list, so A stays at dense position 0 only.
    for i in range(1, 5):
        points.append(
            models.PointStruct(
                id=point_id(f"f{i}"),
                vector={
                    "dense": [1.0, 0.1 * i],
                    "sparse": models.SparseVector(indices=[1], values=[1.0]),
                },
            )
        )
    client.upsert(COLLECTION, points=points)

    cfg = load_preset("lite")
    assert _rrf_score(client, 2, "A") == pytest.approx(1.0 / 2.0, rel=1e-6)
    assert _rrf_score(client, qdrant_rrf_k(cfg.retrieval.rrf_k), "A") == pytest.approx(
        1.0 / 61.0, rel=1e-6
    )


# -------------------------------------------------------------------- sparse IDF (R7)


def test_sparse_index_is_configured_with_the_idf_modifier(client: QdrantClient) -> None:
    """fastembed's BM25 emits TF weights only; without this modifier it is not BM25."""
    client.create_collection(
        COLLECTION, vectors_config=DENSE_CONFIG, sparse_vectors_config=_sparse_config()
    )
    info = client.get_collection(COLLECTION)
    sparse = info.config.params.sparse_vectors
    assert sparse is not None
    assert sparse["sparse"].modifier == models.Modifier.IDF


def test_idf_modifier_changes_sparse_scores(client: QdrantClient) -> None:
    """A term in one document must outweigh a term in all ten for the same term frequency."""
    client.create_collection(
        COLLECTION, vectors_config=DENSE_CONFIG, sparse_vectors_config=_sparse_config()
    )
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(
                id=point_id(f"d{i}"),
                vector={
                    "dense": [1.0, 0.0],
                    "sparse": models.SparseVector(
                        indices=[1, 2] if i == 0 else [1],
                        values=[1.0, 1.0] if i == 0 else [1.0],
                    ),
                },
            )
            for i in range(10)
        ],
    )

    def top_score(term: int) -> float:
        response = client.query_points(
            COLLECTION,
            query=models.SparseVector(indices=[term], values=[1.0]),
            using="sparse",
            limit=1,
        )
        return float(response.points[0].score)

    assert top_score(2) > top_score(1)


# ------------------------------------------------------------------ reranker activation (P8)


def test_reranker_cache_is_dropped_on_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Releasing must actually free the object; the next pass must get a fresh load."""
    built: list[str] = []

    def fake_build(
        tag: str, max_length: int, device: str = "cpu", dtype: str = "float32"
    ) -> object:
        del max_length, device, dtype
        built.append(tag)
        return object()

    monkeypatch.setattr(rerank, "build_reranker", fake_build)
    rerank.release_reranker()

    first = rerank.get_reranker("cache-test", 512, "cpu")
    assert rerank.get_reranker("cache-test", 512, "cpu") is first
    assert built == ["cache-test"]

    rerank.release_reranker()
    second = rerank.get_reranker("cache-test", 512, "cpu")

    assert second is not first
    assert built == ["cache-test", "cache-test"]


def test_sigmoid_once_is_a_single_activation() -> None:
    assert sigmoid_once([0.0])[0] == pytest.approx(0.5)
    assert sigmoid_once([2.0])[0] == pytest.approx(0.880797, abs=1e-6)
    assert sigmoid_once([-2.0])[0] == pytest.approx(0.119203, abs=1e-6)


def test_build_reranker_requests_identity_activation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``predict()`` would apply its own sigmoid when ``num_labels == 1``; construction must
    opt out of it. torch and sentence-transformers are faked so this runs in the contract
    suite, and still fails if the kwarg is dropped or swapped for ``Sigmoid``."""

    class FakeIdentity:
        pass

    class FakeSigmoid:
        pass

    captured: dict[str, object] = {}

    class FakeCrossEncoder:
        def __init__(self, tag: str, **kwargs: object) -> None:
            captured["tag"] = tag
            captured.update(kwargs)

    class FakeFloat32:
        pass

    fake_torch = types.ModuleType("torch")
    fake_torch.nn = types.SimpleNamespace(Identity=FakeIdentity, Sigmoid=FakeSigmoid)
    fake_torch.float32 = FakeFloat32
    fake_transformers = types.ModuleType("sentence_transformers")
    fake_transformers.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_transformers)

    model = rerank.build_reranker("BAAI/bge-reranker-v2-m3", max_length=512)

    assert isinstance(model, FakeCrossEncoder)
    assert captured["tag"] == "BAAI/bge-reranker-v2-m3"
    assert captured["max_length"] == 512
    assert isinstance(captured["activation_fn"], FakeIdentity)
    assert not isinstance(captured["activation_fn"], FakeSigmoid)
    # The runtime dtype reaches the weights, so a preset can halve them without a
    # second activation or a different score scale.
    assert captured["model_kwargs"] == {"torch_dtype": FakeFloat32}


def test_double_activation_would_make_the_bands_a_no_op() -> None:
    """Why ``predict()`` must not be followed by a second sigmoid (spec.md §9.2)."""
    cfg = load_preset("lite")
    raw = [-11.0, -2.0, 0.0, 2.0, 11.0]
    once = sigmoid_once(raw)
    twice = sigmoid_once(once)

    assert once[3] > cfg.gates.rerank_high, "one activation reaches HIGH"
    assert max(twice) < cfg.gates.rerank_high, "two activations can never reach HIGH"
    assert min(twice) > cfg.gates.rerank_low, "two activations can never fall below LOW"


# -------------------------------------------------------------------------- point ids


def test_logical_ids_map_to_stable_uuid_point_ids() -> None:
    """Qdrant accepts only uint64 or UUID point ids; the logical id stays in the payload."""
    child = point_id("c_0123456789ab")
    assert isinstance(child, uuid.UUID)
    assert child.version == 5
    assert child == point_id("c_0123456789ab")
    assert child != point_id("c_0123456789ac")
    assert point_id("p_0123456789ab") != child
