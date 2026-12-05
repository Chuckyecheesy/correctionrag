"""RAGState stays checkpoint-safe: JSON in, JSON out, one reducer (spec.md §13.1)."""

from __future__ import annotations

import operator

from models import ExitReason, TraceEvent
from state import RAGState


def test_state_round_trips_through_json() -> None:
    state = RAGState(query="What was Q3 revenue growth?")
    state = state.model_copy(
        update={"trace": [TraceEvent(node="retrieve", action="initial", elapsed_ms=12.5)]}
    )

    restored = RAGState.model_validate_json(state.model_dump_json())

    assert restored.query == state.query
    assert restored.trace == state.trace
    assert restored.locked_claims == []
    assert restored.exit_reason is ExitReason.VERIFICATION_FAILED


def test_trace_is_the_only_reducer_field() -> None:
    assert operator.add in RAGState.model_fields["trace"].metadata
    for name, field in RAGState.model_fields.items():
        if name != "trace":
            assert operator.add not in field.metadata, f"{name} must be last-write-wins"
