"""Qdrant wiring for RRF and BM25 sparse vectors (spec.md §8.3, §9.1).

Two conventions differ between this project and Qdrant, and both differ silently:

1. **Ranks.** Cormack et al. score ``1 / (k + rank)`` with ``rank`` starting at 1; Qdrant
   scores ``1 / (k + position)`` with ``position`` starting at 0. Reusing the paper's
   constant therefore needs ``k + 1``. Qdrant's own default is ``k = 2``, which is what
   ``models.FusionQuery(fusion=Fusion.RRF)`` uses — it carries no ``k`` field at all, so a
   configured ``rrf_k`` can only reach the engine through ``models.RrfQuery``.
2. **BM25.** ``fastembed``'s ``Qdrant/bm25`` emits term weights only; IDF is applied by
   Qdrant at query time from collection statistics, and the encoder documents that the
   index must be configured with ``modifier="idf"``. Without it the lexical retriever
   degrades to TF-only scoring while still looking like BM25.

Everything here is stdlib-only so the contract suite can import it without qdrant-client.
"""

from __future__ import annotations

RRF_POSITION_OFFSET = 1
"""Qdrant's 0-based position needs one extra unit of ``k`` to match the paper."""

SPARSE_MODIFIER = "idf"
"""Value of ``models.Modifier`` for the BM25 sparse index (``models.Modifier.IDF``)."""


def qdrant_rrf_k(paper_k: int) -> int:
    """Translate the paper's 1-based RRF constant to Qdrant's 0-based convention."""
    if paper_k < 1:
        raise ValueError(f"RRF constant must be >= 1, got {paper_k}")
    return paper_k + RRF_POSITION_OFFSET
