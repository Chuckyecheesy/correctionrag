"""Map benchmark spans and summary sentences to valid claims."""

from __future__ import annotations

import hashlib

from pydantic import ValidationError

from models import AtomicClaim, ParentChunk


def parent_for_context(context: str) -> ParentChunk:
    """One deterministic parent chunk per benchmark context."""
    digest = hashlib.sha1(context.encode("utf-8")).hexdigest()[:12]
    return ParentChunk(
        parent_id=f"p_{digest}",
        doc_id=f"d_{digest}",
        title="Benchmark context",
        heading_path=["context"],
        text=context,
        token_count=max(1, len(context) // 4),
        ordinal=0,
    )


def claim_for(point: str, quote: str, parent_id: str) -> AtomicClaim | None:
    """Build a valid claim, or return None when the annotation breaks the schema.

    Verifier mode has no model-authored interpretation: the annotated span or
    summary sentence is used as both point and interpretation (spec.md §18.1).
    """
    try:
        return AtomicClaim.model_validate(
            {
                "claim_id": "c01",
                "point": point,
                "evidence": [{"parent_id": parent_id, "exact_quote": quote}],
                "interpretation": point,
            }
        )
    except ValidationError:
        return None
