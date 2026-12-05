"""Concrete hybrid retriever: RRF -> cross-encoder -> window -> parents (spec.md §9).

The graph consumes ``Retriever.retrieve(queries)``. This class owns the Qdrant calls and
the one sigmoid, and nothing else: banding and window selection are pure functions so they
can be tested without a client.

Sparse queries use the same BM25 encoder and settings as ingestion. Encoding them with a
different tokenizer produces indices that never intersect the index, which looks like an
empty index rather than a bug.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

from config import AppConfig
from errors import IndexNotReady, RetrievalError
from ingestion.embedding import DenseEncoder, SparseEncoder
from ingestion.ids import point_id
from ingestion.qdrant import qdrant_models
from ingestion.records import Sparse
from models import ParentChunk, RetrievalResult, ScoredChild
from retrieval.fusion import qdrant_rrf_k
from retrieval.rerank import get_reranker, sigmoid_once


class Reranker(Protocol):
    def predict(
        self, pairs: list[tuple[str, str]], batch_size: int
    ) -> Sequence[float]: ...


@dataclass(frozen=True)
class FusedCandidate:
    """One child surviving RRF, with its best score across the active queries."""

    child_id: str
    parent_id: str
    text: str
    rrf_score: float


def band_for(
    score: float, cfg: AppConfig
) -> Literal["HARD_LOW", "MID", "HIGH"]:
    if score >= cfg.gates.rerank_high:
        return "HIGH"
    if score >= cfg.gates.rerank_low:
        return "MID"
    return "HARD_LOW"


def select_window(candidates: list[ScoredChild], cfg: AppConfig) -> list[ScoredChild]:
    """Relative window, one child per parent, first ``max_parents`` (spec.md §9.4)."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda child: child.rerank_score, reverse=True)
    floor = ordered[0].rerank_score - cfg.retrieval.score_window
    chosen: list[ScoredChild] = []
    seen_parents: set[str] = set()
    for child in ordered:
        if child.rerank_score < floor:
            break
        if child.parent_id in seen_parents:
            continue
        seen_parents.add(child.parent_id)
        chosen.append(child)
        if len(chosen) == cfg.retrieval.max_parents:
            break
    return chosen


class HybridRetriever:
    """One pass over the active queries. Raises rather than returning partial evidence."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        client: Any,
        dense: DenseEncoder,
        sparse: SparseEncoder,
        reranker: Reranker | None = None,
    ) -> None:
        self._cfg = cfg
        self._client = client
        self._dense = dense
        self._sparse = sparse
        self._reranker = reranker

    def _ensure_reranker(self) -> Reranker:
        """The injected scorer, or the cached cross-encoder (re)loaded for this pass.

        Not held as an attribute on the production path: the request path releases the
        cross-encoder before every draft, and a repair retrieval has to get it back.
        """
        if self._reranker is not None:
            return self._reranker
        return cast(
            Reranker,
            get_reranker(
                self._cfg.models.reranker.tag,
                self._cfg.models.reranker.max_length,
                self._cfg.runtime.device,
                self._cfg.runtime.dtype,
            ),
        )

    def _query_points(self, dense: list[float], sparse: Sparse) -> list[Any]:
        models = qdrant_models()
        response = self._client.query_points(
            collection_name=self._cfg.paths.collection_children,
            prefetch=[
                models.Prefetch(
                    query=dense,
                    using="dense",
                    limit=self._cfg.retrieval.prefetch_k,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse.indices, values=sparse.values
                    ),
                    using="sparse",
                    limit=self._cfg.retrieval.prefetch_k,
                ),
            ],
            # RrfQuery carries the configured k; FusionQuery has no k field and would
            # silently use Qdrant's default of 2 over 0-based ranks.
            query=models.RrfQuery(
                rrf=models.Rrf(k=qdrant_rrf_k(self._cfg.retrieval.rrf_k))
            ),
            limit=self._cfg.retrieval.child_top_k,
            with_payload=True,
            with_vectors=False,
        )
        return list(response.points)

    def _fuse(
        self, queries: list[str], key_terms: list[str]
    ) -> list[FusedCandidate]:
        dense_vectors = self._dense.embed(queries)
        sparse_queries = [
            " ".join([query, *key_terms]).strip() if key_terms else query
            for query in queries
        ]
        sparse_vectors = self._sparse.embed_queries(sparse_queries)
        if len(dense_vectors) != len(queries) or len(sparse_vectors) != len(queries):
            raise RetrievalError("query encoder returned a mismatched batch")

        best: dict[str, FusedCandidate] = {}
        for dense, sparse in zip(dense_vectors, sparse_vectors, strict=True):
            try:
                points = self._query_points(dense, sparse)
            except Exception as exc:
                raise RetrievalError(f"child search failed: {exc}") from exc
            for point in points:
                payload = point.payload or {}
                child_id = payload.get("child_id")
                parent_id = payload.get("parent_id")
                text = payload.get("text")
                if not isinstance(child_id, str) or not isinstance(parent_id, str):
                    raise RetrievalError("child payload is missing ids")
                if not isinstance(text, str):
                    raise RetrievalError("child payload is missing text")
                score = float(point.score)
                previous = best.get(child_id)
                if previous is None or score > previous.rrf_score:
                    best[child_id] = FusedCandidate(
                        child_id=child_id,
                        parent_id=parent_id,
                        text=text,
                        rrf_score=score,
                    )
        return list(best.values())

    def _rerank(
        self, queries: list[str], rows: list[FusedCandidate]
    ) -> list[ScoredChild]:
        pairs = [(query, row.text) for row in rows for query in queries]
        batch_size = self._cfg.models.reranker.batch_size
        logits = list(self._ensure_reranker().predict(pairs, batch_size=batch_size))
        if len(logits) != len(pairs):
            raise RetrievalError("reranker returned a mismatched batch")
        probabilities = sigmoid_once(logits)

        scored: list[ScoredChild] = []
        for index, row in enumerate(rows):
            start = index * len(queries)
            best = max(probabilities[start : start + len(queries)])
            scored.append(
                ScoredChild(
                    child_id=row.child_id,
                    parent_id=row.parent_id,
                    text=row.text,
                    rrf_score=row.rrf_score,
                    rerank_score=best,
                )
            )
        return scored

    def _parents(self, parent_ids: list[str]) -> list[ParentChunk]:
        try:
            records = self._client.retrieve(
                collection_name=self._cfg.paths.collection_parents,
                ids=[str(point_id(parent_id)) for parent_id in parent_ids],
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise RetrievalError(f"parent expansion failed: {exc}") from exc
        by_id = {
            (record.payload or {}).get("parent_id"): record
            for record in records
            if record.payload
        }
        parents: list[ParentChunk] = []
        for parent_id in parent_ids:
            record = by_id.get(parent_id)
            if record is None:
                continue
            try:
                parents.append(ParentChunk.model_validate(record.payload))
            except ValueError as exc:
                raise RetrievalError(f"malformed parent payload for {parent_id}") from exc
        return parents

    def retrieve(
        self, queries: list[str], key_terms: list[str] | None = None
    ) -> RetrievalResult:
        active = [query.strip() for query in queries if query.strip()]
        if not active:
            raise RetrievalError("retrieval requires at least one non-empty query")

        fused = self._fuse(active, list(key_terms or []))
        if not fused:
            return RetrievalResult(top_score=0.0, candidates=[], band="HARD_LOW")

        scored = sorted(
            self._rerank(active, fused),
            key=lambda child: child.rerank_score,
            reverse=True,
        )
        window = select_window(scored, self._cfg)
        top_score = scored[0].rerank_score
        parents = self._parents([child.parent_id for child in window])
        if not parents:
            return RetrievalResult(
                top_score=top_score,
                candidates=scored,
                selected_parent_ids=[],
                parents=[],
                band="HARD_LOW",
            )
        return RetrievalResult(
            top_score=top_score,
            candidates=scored,
            selected_parent_ids=[parent.parent_id for parent in parents],
            parents=parents,
            band=band_for(top_score, self._cfg),
        )


def build_retriever(cfg: AppConfig) -> HybridRetriever:
    """Construct the production retriever, failing early if the index is missing."""
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:  # pragma: no cover - dependency is in pyproject
        raise IndexNotReady(
            "retrieval needs qdrant-client; install it with: pip install qdrant-client"
        ) from exc

    from ingestion.embedding import FastEmbedSparseEncoder, OllamaDenseEncoder

    client = QdrantClient(path=cfg.paths.qdrant_path)
    for collection in (
        cfg.paths.collection_children,
        cfg.paths.collection_parents,
    ):
        if not client.collection_exists(collection):
            raise IndexNotReady(
                f"collection {collection!r} is missing; run pei-rag ingest"
            )
    # No warm load here: the cross-encoder is built on the first rerank, after the query
    # embeddings, so it is never resident while the Ollama embedder is. The retriever does
    # not hold the object either — ``release_reranker`` drops it before drafting and the
    # next pass reloads it from the shared cache (spec.md §3.3).
    return HybridRetriever(
        cfg,
        client=client,
        dense=OllamaDenseEncoder(cfg),
        sparse=FastEmbedSparseEncoder(cfg),
    )
