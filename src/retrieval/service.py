"""Retrieval service contract (spec.md §9).

The graph depends on this protocol, not on Qdrant or the encoders. A retriever takes the
active queries for one pass (the user query on the first pass, the rewritten queries after
that) and returns the fused, reranked, windowed result with the parents expanded verbatim.

The concrete hybrid implementation lands with §8 ingestion: without indexed collections
there is nothing to query, and faking Qdrant inside the request path would hide that.
"""

from __future__ import annotations

from typing import Protocol

from models import RetrievalResult


class Retriever(Protocol):
    """One retrieval pass over the active queries.

    ``key_terms`` are the rewriter's lexical terms. They are appended to the sparse query
    only; dense and cross-encoder scoring keep the natural-language queries (spec.md §9.1).
    """

    def retrieve(
        self, queries: list[str], key_terms: list[str] | None = None
    ) -> RetrievalResult: ...
