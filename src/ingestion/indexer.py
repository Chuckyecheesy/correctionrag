"""Qdrant collection setup and idempotent upsert (spec.md §8.3).

Two collections: ``pei_children`` (dense + sparse, sparse created with ``Modifier.IDF``)
and ``pei_parents`` (dense only, so parent text comes back in one round trip).

Point ids are UUIDv5 derived from the logical ids (``ingestion.ids``), so re-ingesting an
unchanged corpus upserts the same points instead of duplicating them. Dropping data is
only reachable through ``recreate``, which the CLI gates behind ``--wipe --yes``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol

from config import AppConfig
from ingestion.ids import point_id
from ingestion.qdrant import qdrant_models
from ingestion.records import ChildRecord, ParentRecord


class Indexer(Protocol):
    def ensure_collections(self) -> None: ...

    def indexed_doc_ids(self) -> set[str]: ...

    def upsert_children(self, records: list[ChildRecord]) -> None: ...

    def upsert_parents(self, records: list[ParentRecord]) -> None: ...

    def delete_url_source(
        self,
        source_url: str,
        *,
        previous_source_urls: Iterable[str] = (),
        requested_url: str | None = None,
    ) -> None: ...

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

    def indexed_doc_ids(self) -> set[str]:
        """``doc_id`` values already stored in the parents collection."""
        if not self._exists(self._cfg.paths.collection_parents):
            return set()
        client = self._get_client()
        doc_ids: set[str] = set()
        offset: Any = None
        while True:
            records, offset = client.scroll(
                collection_name=self._cfg.paths.collection_parents,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = record.payload or {}
                doc_id = payload.get("doc_id")
                if isinstance(doc_id, str):
                    doc_ids.add(doc_id)
            if offset is None:
                break
        return doc_ids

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

    def delete_url_source(
        self,
        source_url: str,
        *,
        previous_source_urls: Iterable[str] = (),
        requested_url: str | None = None,
    ) -> None:
        """Delete every parent and child ingested from one URL source (spec.md §8.4).

        A tracked parent is deleted only when its payload ``requested_url`` equals the
        operator's URL, so two requested URLs sharing a redirect target do not affect
        each other. Legacy parents with no ``requested_url`` are matched by payload
        ``source_url`` against the new URL and previous redirect targets. Deleting those
        parent ids from both collections also removes their children. Called before
        upserting a refreshed snapshot so old chunks cannot stay alongside the new ones
        without a full ``--wipe``.
        """
        client = self._get_client()
        models = qdrant_models()
        parents = self._cfg.paths.collection_parents
        children = self._cfg.paths.collection_children
        targets = list(dict.fromkeys([source_url, *previous_source_urls]))
        conditions = [
            models.FieldCondition(
                key="source_url", match=models.MatchAny(any=targets)
            )
        ]
        if requested_url is not None:
            conditions.append(
                models.FieldCondition(
                    key="requested_url", match=models.MatchValue(value=requested_url)
                )
            )
        lookup = models.Filter(should=conditions)
        parent_ids: list[str] = []
        offset: Any = None
        while True:
            records, offset = client.scroll(
                collection_name=parents,
                scroll_filter=lookup,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = record.payload or {}
                parent_id = payload.get("parent_id")
                if not isinstance(parent_id, str):
                    continue
                stored_requested = payload.get("requested_url")
                if stored_requested is None:
                    if payload.get("source_url") in targets:
                        parent_ids.append(parent_id)
                elif requested_url is not None and stored_requested == requested_url:
                    parent_ids.append(parent_id)
            if offset is None:
                break
        if not parent_ids:
            return
        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="parent_id", match=models.MatchAny(any=parent_ids)
                    )
                ]
            )
        )
        client.delete(collection_name=children, points_selector=selector, wait=True)
        client.delete(collection_name=parents, points_selector=selector, wait=True)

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
                    "requested_url": record.parent.requested_url,
                },
            )
            for record in records
        ]
        self._get_client().upsert(
            collection_name=self._cfg.paths.collection_parents,
            points=points,
            wait=True,
        )
