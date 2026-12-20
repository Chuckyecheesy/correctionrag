"""QdrantIndexer.delete_url_source removes only one URL's chunks (spec.md §8.4)."""

from __future__ import annotations

from qdrant_client import QdrantClient

from config import load_preset
from ingestion.indexer import QdrantIndexer
from ingestion.records import ChildRecord, ParentRecord, Sparse
from models import ChildChunk, ParentChunk

URL_A = "https://docs.example.com/a"
URL_B = "https://docs.example.com/b"
P_A = "p_00000000000a"
P_B = "p_00000000000b"
P_LOCAL = "p_00000000000c"
C_A = "c_00000000000a"
C_B = "c_00000000000b"
C_LOCAL = "c_00000000000c"


def make_parent(parent_id: str, source_url: str | None) -> ParentChunk:
    return ParentChunk(
        parent_id=parent_id,
        doc_id="d_0123456789ab",
        title="Policy",
        heading_path=["Policy"],
        text="Deleted records remain recoverable for 21 days before permanent removal.",
        token_count=20,
        ordinal=0,
        source_url=source_url,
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
