"""Qdrant collection setup and idempotent upsert (spec.md §8.3).

Two collections: ``pei_children`` (dense + sparse, sparse created with ``Modifier.IDF``)
and ``pei_parents`` (dense only, so parent text comes back in one round trip).

Point ids are UUIDv5 derived from the logical ids (``ingestion.ids``), so re-ingesting an
unchanged corpus upserts the same points instead of duplicating them. Dropping data is
only reachable through ``recreate``, which the CLI gates behind ``--wipe --yes``.
"""

from __future__ import annotations

from typing import Any, Protocol

from config import AppConfig
from ingestion.ids import point_id
from ingestion.qdrant import qdrant_models
from ingestion.records import ChildRecord, ParentRecord


class Indexer(Protocol):
    def ensure_collections(self) -> None: ...

    def upsert_children(self, records: list[ChildRecord]) -> None: ...

    def upsert_parents(self, records: list[ParentRecord]) -> None: ...

    def recreate(self) -> None: ...


class QdrantIndexer:
    """Embedded Qdrant client. Path comes from ``paths.qdrant_path``."""

    def __init__(self, cfg: AppConfig, *, client: Any | None = None) -> None:
        self._cfg = cfg
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:  # pragma: no cover - dependency is in pyproject
                raise ImportError(
                    "indexing needs qdrant-client; install it with: pip install qdrant-client"
                ) from exc
            self._client = QdrantClient(path=self._cfg.paths.qdrant_path)
        return self._client

    def _exists(self, name: str) -> bool:
        return bool(self._get_client().collection_exists(name))

    def ensure_collections(self) -> None:
        models = qdrant_models()
        client = self._get_client()
        children = self._cfg.paths.collection_children
        parents = self._cfg.paths.collection_parents

        if not self._exists(children):
            client.create_collection(
                collection_name=children,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self._cfg.models.embedder.dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
        if not self._exists(parents):
            client.create_collection(
                collection_name=parents,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self._cfg.models.embedder.dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
            )

    def recreate(self) -> None:
        client = self._get_client()
        for name in (
            self._cfg.paths.collection_children,
            self._cfg.paths.collection_parents,
        ):
            if self._exists(name):
                client.delete_collection(name)
        self.ensure_collections()

    def upsert_children(self, records: list[ChildRecord]) -> None:
        if not records:
            return
        models = qdrant_models()
        points = [
            models.PointStruct(
                id=str(point_id(record.child.child_id)),
                vector={
                    "dense": record.dense,
                    "sparse": models.SparseVector(
                        indices=record.sparse.indices, values=record.sparse.values
                    ),
                },
                payload={
                    "child_id": record.child.child_id,
                    "parent_id": record.child.parent_id,
                    "doc_id": record.child.doc_id,
                    "text": record.child.text,
                    "ordinal": record.child.ordinal,
                },
            )
            for record in records
        ]
        self._get_client().upsert(
            collection_name=self._cfg.paths.collection_children,
            points=points,
            wait=True,
        )

    def upsert_parents(self, records: list[ParentRecord]) -> None:
        if not records:
            return
        models = qdrant_models()
        points = [
            models.PointStruct(
                id=str(point_id(record.parent.parent_id)),
                vector={"dense": record.dense},
                payload={
                    "parent_id": record.parent.parent_id,
                    "doc_id": record.parent.doc_id,
                    "title": record.parent.title,
                    "heading_path": record.parent.heading_path,
                    "text": record.parent.text,
                    "token_count": record.parent.token_count,
                    "ordinal": record.parent.ordinal,
                    "source_url": record.parent.source_url,
                },
            )
            for record in records
        ]
        self._get_client().upsert(
            collection_name=self._cfg.paths.collection_parents,
            points=points,
            wait=True,
        )
