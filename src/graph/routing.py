"""Pure routing (spec.md §9.3, §12.2, §13).

Two questions, kept free of side effects so the graph can answer them from state alone:

- After retrieval, is the evidence good enough to draft, worth one rewrite, or out of
  scope? (``route_after_retrieve``)
- After verification, does the attempt need a repair retrieval, another draft, or is it
  time to assemble? (``repair_plan``)

The spec splits the repair decision in two: the node decides and mutates its counters, and
the conditional edge reads only the persisted ``next_action``. ``repair_plan`` is the pure
decision half; ``route_after_repair`` is the edge half. A node that increments counters has
to call the first, persist the result, and let the second map it to a node name.
"""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from config import AppConfig
from models import FailurePacket
from state import RAGState

RetrieveRoute = Literal["short_circuit", "rewrite", "draft", "assemble"]
RepairAction = Literal["draft", "retrieve_repair", "assemble"]
RepairRoute = Literal["draft_pei", "rewrite_query", "assemble"]


class RepairUpdate(TypedDict):
    """The partial state a repair node merges after applying ``repair_update``."""

    next_action: RepairAction
    retry_count: NotRequired[int]
    repair_retrievals: NotRequired[int]
    retrieval_mode: NotRequired[Literal["repair_pending"]]


def route_after_retrieve(state: RAGState, cfg: AppConfig) -> RetrieveRoute:
    """Band routing (spec.md §9.3): hard exit, one rewrite, or draft.

    ``cfg`` is part of the graph edge signature but the bands are already resolved into
    ``state.band``; the thresholds live in Gate/retrieval code, not here.
    """
    if state.band == "HARD_LOW":
        if state.retrieval_mode == "initial":
            return "short_circuit"  # nothing relevant on the first pass: 0 LLM calls
        return "assemble"  # partial answer from locked claims, or the fallback
    if (
        state.retrieval_mode == "initial"
        and state.rewrite_count == 0
        and state.band == "MID"
    ):
        return "rewrite"
    return "draft"


def blocking_packets(state: RAGState) -> list[FailurePacket]:
    """Packets that must be answered before assembling (spec.md §12.2).

    Normally only repairable packets block. When nothing survived the attempt, every
    packet blocks: otherwise an attempt where all claims were dropped for non-repairable
    reasons would look clean, assemble a fallback, and never retry.
    """
    if state.attempt_locked_count == 0:
        return list(state.failure_packets)
    return [packet for packet in state.failure_packets if packet.repairable]


def evidence_gap(packets: list[FailurePacket]) -> bool:
    """True when every failing claim could be helped by different evidence.

    One pure wording failure is enough to make re-retrieval wasteful: it would fetch the
    same parents and spend the single repair retrieval on nothing. Empty is not a gap.
    """
    return bool(packets) and all(packet.evidence_missing for packet in packets)


def repair_plan(state: RAGState, cfg: AppConfig) -> RepairAction:
    """The §12.2 decision, without mutating anything.

    The caller increments ``retry_count`` unless the plan is ``assemble``, and
    ``repair_retrievals`` only for ``retrieve_repair``; ``route_after_repair`` then reads
    the persisted action.
    """
    blocking = blocking_packets(state)
    if not blocking or state.retry_count >= cfg.limits.max_retries:
        return "assemble"
    if (
        any(packet.origin in {"A", "B"} for packet in blocking)
        and state.repair_retrievals < 1
        and evidence_gap(blocking)
    ):
        return "retrieve_repair"
    return "draft"  # C-only, SCHEMA, or a wording gap: another draft, no re-retrieval


def repair_update(state: RAGState, cfg: AppConfig) -> RepairUpdate:
    """The state the repair node must merge: the plan, and only the counters it spends.

    Always persists ``next_action`` (including ``assemble``, which must not leave a stale
    ``draft`` behind). ``retry_count`` is spent on any further work; the single repair
    retrieval is spent only when the plan is ``retrieve_repair``.
    """
    plan = repair_plan(state, cfg)
    update: RepairUpdate = {"next_action": plan}
    if plan != "assemble":
        update["retry_count"] = state.retry_count + 1
        if plan == "retrieve_repair":
            update["repair_retrievals"] = state.repair_retrievals + 1
            update["retrieval_mode"] = "repair_pending"
    return update


def route_after_repair(state: RAGState) -> RepairRoute:
    """Map the persisted ``next_action`` to a node; reads nothing else (spec.md §12.2)."""
    if state.next_action == "assemble":
        return "assemble"
    if state.next_action == "retrieve_repair":
        return "rewrite_query"
    return "draft_pei"
