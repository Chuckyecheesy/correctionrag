"""RAGState for the LangGraph state machine (spec.md §13.1).

Every field except ``trace`` is last-write-wins, and nodes return *partial* dicts rather
than whole states. ``trace`` is the only reducer (``operator.add``), which is what lets a
node append one event without reading the events written by another branch.

The model is JSON-serialisable by construction — no ``Any``, no arbitrary objects — so
``MemorySaver`` checkpoints work and integration tests can assert on serialised snapshots
instead of on internals.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from models import (
    AtomicClaim,
    CriticVerdict,
    ExitReason,
    FailurePacket,
    FieldTruncation,
    GateAResult,
    GateBResult,
    ParentChunk,
    PEIDraftOutput,
    ScoredChild,
    Telemetry,
    TraceEvent,
)


class RAGState(BaseModel):
    # request
    query: str
    query_id: str = ""
    request_started_ms: float = 0.0  # time.perf_counter ms; total_ms starts here

    # retrieval
    active_queries: list[str] = Field(default_factory=list)
    key_terms: list[str] = Field(default_factory=list)
    retrieval_mode: Literal["initial", "rewrite", "repair_pending", "repair"] = "initial"
    retrieval_passes: int = 0
    rewrite_count: int = 0
    repair_retrievals: int = 0
    top_score: float = 0.0
    band: Literal["HARD_LOW", "MID", "HIGH"] = "HARD_LOW"
    candidates: list[ScoredChild] = Field(default_factory=list)
    selected_parent_ids: list[str] = Field(default_factory=list)
    parents_by_id: dict[str, ParentChunk] = Field(default_factory=dict)

    # drafting
    draft: PEIDraftOutput | None = None
    draft_attempts: int = 0
    attempt_locked_count: int = 0  # claims locked by the attempt just parsed
    unanswerable_aspects: list[str] = Field(default_factory=list)
    truncations: dict[str, list[FieldTruncation]] = Field(default_factory=dict)

    # verification
    gate_a: dict[str, GateAResult] = Field(default_factory=dict)
    gate_b: dict[str, GateBResult] = Field(default_factory=dict)
    gate_c: dict[str, CriticVerdict] = Field(default_factory=dict)
    locked_claims: list[AtomicClaim] = Field(default_factory=list)

    # repair control
    retry_count: int = 0
    failure_packets: list[FailurePacket] = Field(default_factory=list)
    next_action: Literal["draft", "retrieve_repair", "assemble"] = "draft"

    # output
    final_answer: str | None = None
    exit_reason: ExitReason = ExitReason.VERIFICATION_FAILED
    telemetry: Telemetry = Field(default_factory=Telemetry)
    trace: Annotated[list[TraceEvent], operator.add] = Field(default_factory=list)
