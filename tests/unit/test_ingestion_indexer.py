"""QdrantIndexer.delete_url_source removes only one URL's chunks (spec.md §8.4)."""

from __future__ import annotations

from qdrant_client import QdrantClient

from config import load_preset
from ingestion.indexer import QdrantIndexer
from ingestion.records import ChildRecord, ParentRecord, Sparse
from models import ChildChunk, ParentChunk

URL_A = "https://docs.example.com/a"
URL_B = "https://docs.example.com/b"
URL_REQ = "http://docs.example.com/start"
URL_OLD = "https://docs.example.com/v1"
URL_NEW = "https://docs.example.com/v2"
URL_TRACKED = "https://docs.example.com/tracked"
URL_OTHER = "https://docs.example.com/other"
URL_OTHER_REQ = "http://docs.example.com/other-start"
URL_SHARED = "https://docs.example.com/shared"
URL_REQ_A = "http://docs.example.com/start-a"
URL_REQ_B = "http://docs.example.com/start-b"
URL_NEW_A = "https://docs.example.com/new-a"
P_A = "p_00000000000a"
P_B = "p_00000000000b"
P_LOCAL = "p_00000000000c"
P_TRACKED = "p_00000000000d"
P_OTHER = "p_00000000000e"
P_SHARED_A = "p_00000000000f"
P_SHARED_B = "p_000000000010"
P_LEGACY = "p_000000000011"
C_A = "c_00000000000a"
C_B = "c_00000000000b"
C_LOCAL = "c_00000000000c"
C_TRACKED = "c_00000000000d"
C_OTHER = "c_00000000000e"
C_SHARED_A = "c_00000000000f"
C_SHARED_B = "c_000000000010"
C_LEGACY = "c_000000000011"


def make_parent(
    parent_id: str, source_url: str | None, requested_url: str | None = None
) -> ParentChunk:
    return ParentChunk(
        parent_id=parent_id,
        doc_id="d_0123456789ab",
        title="Policy",
        heading_path=["Policy"],
        text="Deleted records remain recoverable for 21 days before permanent removal.",
        token_count=20,
        ordinal=0,
        source_url=source_url,
        requested_url=requested_url,
    )


def make_child(child_id: str, parent_id: str) -> ChildChunk:
    return ChildChunk(
        child_id=child_id,
        parent_id=parent_id,
        doc_id="d_0123456789ab",
        text="Deleted records remain recoverable for 21 days before permanent removal.",
        token_count=20,
        ordinal=0,
    )


def _payload_ids(client: QdrantClient, collection: str, key: str) -> set[str]:
    records, _ = client.scroll(collection_name=collection, limit=20, with_payload=True)
    return {str(record.payload[key]) for record in records if record.payload}


def test_indexed_doc_ids_returns_stored_parent_doc_ids() -> None:
    cfg = load_preset("lite")
    indexer = QdrantIndexer(cfg, client=QdrantClient(":memory:"))
    assert indexer.indexed_doc_ids() == set()

    indexer.ensure_collections()
    assert indexer.indexed_doc_ids() == set()

    dense = [1.0] + [0.0] * (cfg.models.embedder.dense_dim - 1)
    parent = make_parent(P_A, None)
    indexer.upsert_parents([ParentRecord(parent=parent, dense=dense)])

    assert indexer.indexed_doc_ids() == {parent.doc_id}


def test_delete_url_source_removes_only_that_urls_chunks() -> None:
    cfg = load_preset("lite")
    client = QdrantClient(":memory:")
    indexer = QdrantIndexer(cfg, client=client)
    indexer.ensure_collections()
    dense = [1.0] + [0.0] * (cfg.models.embedder.dense_dim - 1)
    parents = [
        make_parent(P_A, URL_A),
        make_parent(P_B, URL_B),
        make_parent(P_LOCAL, None),
    ]
    children = [
        make_child(C_A, P_A),
        make_child(C_B, P_B),
        make_child(C_LOCAL, P_LOCAL),
    ]
    indexer.upsert_parents([ParentRecord(parent=p, dense=dense) for p in parents])
    indexer.upsert_children(
        [
            ChildRecord(child=c, dense=dense, sparse=Sparse(indices=[1], values=[1.0]))
            for c in children
        ]
    )

    indexer.delete_url_source(URL_A)

    parent_key = "parent_id"
    child_key = "child_id"
    parents_collection = cfg.paths.collection_parents
    children_collection = cfg.paths.collection_children
    assert _payload_ids(client, parents_collection, parent_key) == {P_B, P_LOCAL}
    assert _payload_ids(client, children_collection, child_key) == {C_B, C_LOCAL}

    # Deleting an unknown URL is a no-op; surviving chunks stay untouched.
    indexer.delete_url_source("https://docs.example.com/missing")
    assert _payload_ids(client, parents_collection, parent_key) == {P_B, P_LOCAL}
    assert _payload_ids(client, children_collection, child_key) == {C_B, C_LOCAL}


def test_delete_url_source_covers_previous_redirect_target_and_requested_url() -> None:
    """A redirect change leaves the old target's chunks under the requested URL."""
    cfg = load_preset("lite")
    client = QdrantClient(":memory:")
    indexer = QdrantIndexer(cfg, client=client)
    indexer.ensure_collections()
    dense = [1.0] + [0.0] * (cfg.models.embedder.dense_dim - 1)
    parents = [
        make_parent(P_A, URL_OLD),  # old redirect target, no requested_url stored
        make_parent(P_TRACKED, URL_TRACKED, URL_REQ),  # same requested URL
        make_parent(P_OTHER, URL_OTHER, URL_OTHER_REQ),
        make_parent(P_LOCAL, None),
    ]
    children = [
        make_child(C_A, P_A),
        make_child(C_TRACKED, P_TRACKED),
        make_child(C_OTHER, P_OTHER),
        make_child(C_LOCAL, P_LOCAL),
    ]
    indexer.upsert_parents([ParentRecord(parent=p, dense=dense) for p in parents])
    indexer.upsert_children(
        [
            ChildRecord(child=c, dense=dense, sparse=Sparse(indices=[1], values=[1.0]))
            for c in children
        ]
    )

    indexer.delete_url_source(
        URL_NEW, previous_source_urls=(URL_OLD,), requested_url=URL_REQ
    )

    parents_collection = cfg.paths.collection_parents
    children_collection = cfg.paths.collection_children
    assert _payload_ids(client, parents_collection, "parent_id") == {P_OTHER, P_LOCAL}
    assert _payload_ids(client, children_collection, "child_id") == {C_OTHER, C_LOCAL}


def test_delete_url_source_keeps_another_requested_url_sharing_the_old_target() -> None:
    """Two requested URLs redirect to one target; refreshing one must not delete the other."""
    cfg = load_preset("lite")
    client = QdrantClient(":memory:")
    indexer = QdrantIndexer(cfg, client=client)
    indexer.ensure_collections()
    dense = [1.0] + [0.0] * (cfg.models.embedder.dense_dim - 1)
    parents = [
        make_parent(P_SHARED_A, URL_SHARED, URL_REQ_A),
        make_parent(P_SHARED_B, URL_SHARED, URL_REQ_B),
        make_parent(P_LEGACY, URL_SHARED),  # legacy chunk with no requested_url
        make_parent(P_OTHER, URL_OTHER, URL_OTHER_REQ),
    ]
    children = [
        make_child(C_SHARED_A, P_SHARED_A),
        make_child(C_SHARED_B, P_SHARED_B),
        make_child(C_LEGACY, P_LEGACY),
        make_child(C_OTHER, P_OTHER),
    ]
    indexer.upsert_parents([ParentRecord(parent=p, dense=dense) for p in parents])
    indexer.upsert_children(
        [
            ChildRecord(child=c, dense=dense, sparse=Sparse(indices=[1], values=[1.0]))
            for c in children
        ]
    )

    indexer.delete_url_source(
        URL_NEW_A, previous_source_urls=(URL_SHARED,), requested_url=URL_REQ_A
    )

    parents_collection = cfg.paths.collection_parents
    children_collection = cfg.paths.collection_children
    # URL_REQ_A and the unowned legacy chunk go; URL_REQ_B shares the target but stays.
    assert _payload_ids(client, parents_collection, "parent_id") == {
        P_SHARED_B,
        P_OTHER,
    }
    assert _payload_ids(client, children_collection, "child_id") == {
        C_SHARED_B,
        C_OTHER,
    }
