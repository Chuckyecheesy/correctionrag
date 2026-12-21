"""Offline ingestion pipeline: parse -> chunk -> embed -> index (spec.md §8).

Called only by ``pei-rag ingest``; never from the request path. Every collaborator is
injected so the roundtrip test can run the real parser and chunker against fake encoders
and an in-memory indexer, without models or a Qdrant server.

The whole corpus is parsed and chunked before embedding, because BM25 needs the measured
mean child length at encoder-construction time.
"""

from __future__ import annotations

from pathlib import Path

from config import AppConfig
from errors import IngestionError
from ingestion.chunker import TokenCounter, chunk_document
from ingestion.embedding import DenseEncoder, SparseEncoder
from ingestion.indexer import Indexer
from ingestion.parser import SUPPORTED_SUFFIXES, parse_file
from ingestion.records import ChildRecord, IngestStats, ParentRecord
from models import ChildChunk, ParentChunk


def discover_files(raw_dir: Path) -> list[Path]:
    """Every supported file below ``raw_dir``, sorted for deterministic ordinals."""

    def supported(path: Path) -> bool:
        return path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES

    return sorted(path for path in raw_dir.rglob("*") if supported(path))


def ingest_directory(
    raw_dir: Path,
    cfg: AppConfig,
    *,
    counter: TokenCounter,
    dense: DenseEncoder,
    sparse: SparseEncoder,
    indexer: Indexer,
    wipe: bool = False,
    confirmed: bool = False,
    skip_unchanged_local: bool = False,
) -> IngestStats:
    """Ingest every supported file below ``raw_dir``.

    Re-running is an idempotent upsert because ids are content-derived. ``wipe`` drops
    both collections and therefore requires ``confirmed``; the CLI raises before calling
    this if ``--yes`` is missing. ``skip_unchanged_local`` (used by ``refresh``) skips
    local files whose content-derived ``doc_id`` is already indexed.
    """
    raw_dir = raw_dir.resolve()
    if not raw_dir.is_dir():
        raise IngestionError(f"not a directory: {raw_dir}")
    if wipe and not confirmed:
        raise IngestionError("--wipe deletes both collections and requires --yes")

    files = discover_files(raw_dir)
    if not files:
        raise IngestionError(f"no supported source files below {raw_dir}")

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []
    documents = 0
    has_skipped_document = False
    indexed_doc_ids = indexer.indexed_doc_ids() if skip_unchanged_local else set()
    url_deletions: list[tuple[str, tuple[str, ...], str | None]] = []
    for path in files:
        document = parse_file(path)
        if document.source_url is not None and not document.unchanged:
            deletion = (
                document.source_url,
                tuple(document.previous_source_urls),
                document.requested_url,
            )
            if deletion not in url_deletions:
                url_deletions.append(deletion)
        if document.removed:
            # A 404/410 tombstone: delete the old chunks, ingest nothing from it.
            has_skipped_document = True
            continue
        if document.unchanged or (
            skip_unchanged_local
            and document.source_url is None
            and document.doc_id in indexed_doc_ids
        ):
            # A 304, identical bytes, or an already indexed local file: keep old chunks.
            has_skipped_document = True
            continue
        document_parents, document_children = chunk_document(document, counter, cfg)
        if not document_parents:
            continue
        documents += 1
        parents.extend(document_parents)
        children.extend(document_children)

    if not parents and not has_skipped_document:
        raise IngestionError(
            f"no chunk reached {cfg.chunking.parent_tokens} tokens worth keeping "
            f"below {raw_dir}"
        )

    if children:
        sparse.configure_avg_len(
            sum(child.token_count for child in children) / len(children)
        )

    if wipe:
        indexer.recreate()
    else:
        indexer.ensure_collections()

    parent_vectors = dense.embed([parent.text for parent in parents]) if parents else []
    child_dense = dense.embed([child.text for child in children]) if children else []
    child_sparse = sparse.embed([child.text for child in children]) if children else []
    if (
        len(parent_vectors) != len(parents)
        or len(child_dense) != len(children)
        or len(child_sparse) != len(children)
    ):
        raise IngestionError("encoder returned a batch that does not match the chunks")

    # A refreshed URL snapshot replaces that URL's previous chunks before upserting the
    # new ones; embeddings are already built, so an encoder failure leaves the old index
    # intact. With --wipe both collections are empty, so the targeted delete is unnecessary.
    if not wipe:
        for source_url, previous_source_urls, requested_url in url_deletions:
            indexer.delete_url_source(
                source_url,
                previous_source_urls=previous_source_urls,
                requested_url=requested_url,
            )

    indexer.upsert_parents(
        [
            ParentRecord(parent=parent, dense=vector)
            for parent, vector in zip(parents, parent_vectors, strict=True)
        ]
    )
    indexer.upsert_children(
        [
            ChildRecord(child=child, dense=dense_vector, sparse=sparse_vector)
            for child, dense_vector, sparse_vector in zip(
                children, child_dense, child_sparse, strict=True
            )
        ]
    )
    return IngestStats(
        documents=documents,
        parents=len(parents),
        children=len(children),
    )
