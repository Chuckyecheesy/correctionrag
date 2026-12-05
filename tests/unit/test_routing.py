"""Routing is pure and fail-closed (spec.md §9.3, §12.2; cases R1-R3, G3, G4).

The routing layer decides; the nodes mutate counters. These tests assert the decision and
the exact retry arithmetic the node must apply, without a graph.
"""

from __future__ import annotations

from typing import Literal

import pytest

from config import AppConfig, load_preset
from graph.routing import (
    blocking_packets,
    evidence_gap,
    repair_plan,
    repair_update,
    route_after_repair,
    route_after_retrieve,
)
from models import FailurePacket
from state import RAGState


@pytest.fixture
def cfg() -> AppConfig:
    return load_preset("lite")


def packet(
    claim_id: str = "c01",
    origin: Literal["A", "B", "C", "SCHEMA"] = "A",
    *,
    evidence_missing: bool = True,
    repairable: bool = True,
    code: str = "QUOTE_NOT_FOUND",
) -> FailurePacket:
    return FailurePacket(
        claim_id=claim_id,
        origin=origin,
        code=code,
        detail="defect",
        evidence_missing=evidence_missing,
        repairable=repairable,
        repair_hint="fix it",
    )


def state(**fields: object) -> RAGState:
    return RAGState.model_validate({"query": "What was revenue?", **fields})


# ------------------------------------------------------------------------------ R1


def test_r1_initial_hard_low_short_circuits(cfg: AppConfig) -> None:
    """Out of scope on the first pass: no rewrite, no draft, no LLM call."""
    s = state(band="HARD_LOW", retrieval_mode="initial", top_score=0.44)

    assert route_after_retrieve(s, cfg) == "short_circuit"


def test_r1_hard_low_after_a_pass_assembles_instead(cfg: AppConfig) -> None:
    """Only the first pass may exit with 0 LLM calls; later passes assemble partials."""
    s = state(band="HARD_LOW", retrieval_mode="repair", rewrite_count=1)

    assert route_after_retrieve(s, cfg) == "assemble"


# ------------------------------------------------------------------------------ R2


def test_r2_initial_mid_band_rewrites_exactly_once(cfg: AppConfig) -> None:
    initial = state(band="MID", retrieval_mode="initial", rewrite_count=0, top_score=0.60)
    assert route_after_retrieve(initial, cfg) == "rewrite"

    # rewrite_query has run: mode is rewrite, count is 1, and the re-retrieval scores MID.
    after_rewrite = state(
        band="MID", retrieval_mode="rewrite", rewrite_count=1, retrieval_passes=2
    )
    assert route_after_retrieve(after_rewrite, cfg) == "draft"


def test_r2_rewrite_is_not_repeated_on_a_repair_pass(cfg: AppConfig) -> None:
    s = state(band="MID", retrieval_mode="repair", rewrite_count=1)

    assert route_after_retrieve(s, cfg) == "draft"


# ------------------------------------------------------------------------------ R3


def test_r3_post_rewrite_below_floor_assembles(cfg: AppConfig) -> None:
    """The rewrite was paid for; below the floor the next step is assembly, not a draft."""
    s = state(band="HARD_LOW", retrieval_mode="rewrite", rewrite_count=1, top_score=0.40)

    assert route_after_retrieve(s, cfg) == "assemble"


# ------------------------------------------------------------------------ G3 / G4


def test_g3_c_only_failure_redrafts_without_retrieval(cfg: AppConfig) -> None:
    s = state(
        retry_count=0,
        repair_retrievals=0,
        attempt_locked_count=2,
        failure_packets=[
            packet(origin="C", evidence_missing=False, code="CAUSAL_LEAP")
        ],
    )

    assert repair_plan(s, cfg) == "draft"


def test_g4_a_failure_retrieves_once_then_redrafts(cfg: AppConfig) -> None:
    gap = packet(origin="A", evidence_missing=True)
    first = state(
        retry_count=0, repair_retrievals=0, attempt_locked_count=1, failure_packets=[gap]
    )
    assert repair_plan(first, cfg) == "retrieve_repair"

    # The node applied the plan: one retrieval, one retry, same evidence gap.
    second = first.model_copy(update={"repair_retrievals": 1, "retry_count": 1})
    assert repair_plan(second, cfg) == "draft"

    # Even a fresh attempt cannot spend a second repair retrieval.
    third = second.model_copy(update={"retry_count": 2, "attempt_locked_count": 1})
    assert repair_plan(third, cfg) == "assemble"


def test_g4_mixed_failures_skip_retrieval_for_a_wording_defect(cfg: AppConfig) -> None:
    """One non-evidence packet makes re-retrieval pointless: draft instead."""
    s = state(
        attempt_locked_count=1,
        failure_packets=[
            packet("c01", "A", evidence_missing=True),
            packet("c02", "C", evidence_missing=False, code="CAUSAL_LEAP"),
        ],
    )

    assert evidence_gap(s.failure_packets) is False
    assert repair_plan(s, cfg) == "draft"


def test_retry_ceiling_assembles_without_bumping_anything(cfg: AppConfig) -> None:
    s = state(
        retry_count=cfg.limits.max_retries,
        attempt_locked_count=1,
        failure_packets=[packet(origin="B", evidence_missing=False)],
    )

    assert repair_plan(s, cfg) == "assemble"


def test_non_repairable_packet_blocks_only_when_nothing_survived(cfg: AppConfig) -> None:
    """The promotion keeps retry_count a truthful count of attempts (spec.md §12.2)."""
    capped = packet(
        origin="SCHEMA", repairable=False, evidence_missing=False, code="FIELD_OVERLENGTH"
    )

    surviving = state(attempt_locked_count=1, failure_packets=[capped])
    assert blocking_packets(surviving) == []
    assert repair_plan(surviving, cfg) == "assemble"

    nothing_survived = state(attempt_locked_count=0, failure_packets=[capped])
    assert blocking_packets(nothing_survived) == [capped]
    assert repair_plan(nothing_survived, cfg) == "draft"


def apply_plan(s: RAGState, cfg: AppConfig) -> tuple[RAGState, str]:
    """Merge the real node update, so the arithmetic under test is production code."""
    update = repair_update(s, cfg)
    return s.model_copy(update=update), update["next_action"]


def test_node_applies_retry_and_repair_counters_exactly(cfg: AppConfig) -> None:
    """draft: retry +1; retrieve_repair: retry +1 and retrieval +1; assemble: neither."""
    draft_state, draft_plan = apply_plan(
        state(
            attempt_locked_count=1,
            failure_packets=[packet(origin="C", evidence_missing=False, code="CAUSAL_LEAP")],
        ),
        cfg,
    )
    assert draft_plan == "draft"
    assert (draft_state.retry_count, draft_state.repair_retrievals) == (1, 0)
    assert draft_state.next_action == "draft"
    assert route_after_repair(draft_state) == "draft_pei"

    retrieval_state, retrieval_plan = apply_plan(
        state(attempt_locked_count=1, failure_packets=[packet(origin="A")]), cfg
    )
    assert retrieval_plan == "retrieve_repair"
    assert (retrieval_state.retry_count, retrieval_state.repair_retrievals) == (1, 1)
    assert retrieval_state.retrieval_mode == "repair_pending"
    assert retrieval_state.next_action == "retrieve_repair"
    assert route_after_repair(retrieval_state) == "rewrite_query"

    exhausted, assemble_plan = apply_plan(
        state(
            retry_count=cfg.limits.max_retries,
            attempt_locked_count=1,
            failure_packets=[packet(origin="B", evidence_missing=False)],
        ),
        cfg,
    )
    assert assemble_plan == "assemble"
    assert (exhausted.retry_count, exhausted.repair_retrievals) == (
        cfg.limits.max_retries,
        0,
    )
    assert exhausted.next_action == "assemble"
    assert route_after_repair(exhausted) == "assemble"


def test_node_leaves_a_clean_attempt_untouched(cfg: AppConfig) -> None:
    clean = state(attempt_locked_count=2, failure_packets=[])

    applied, plan = apply_plan(clean, cfg)

    assert plan == "assemble"
    assert (applied.retry_count, applied.repair_retrievals) == (0, 0)
    assert applied.next_action == "assemble"
    assert route_after_repair(applied) == "assemble"


def test_next_action_alone_decides_the_edge(cfg: AppConfig) -> None:
    """A blocking packet cannot override a persisted assemble (spec.md §12.2)."""
    s = state(
        next_action="assemble",
        retry_count=0,
        attempt_locked_count=0,
        failure_packets=[packet(origin="A", repairable=False)],
    )

    assert route_after_repair(s) == "assemble"


def test_promoted_non_repairable_evidence_packet_still_retrieves(
    cfg: AppConfig,
) -> None:
    """The promotion restores a dropped A claim to blocking, gap and all."""
    s = state(
        attempt_locked_count=0,
        retry_count=0,
        repair_retrievals=0,
        failure_packets=[packet(origin="A", repairable=False, evidence_missing=True)],
    )

    assert repair_plan(s, cfg) == "retrieve_repair"


def test_empty_packet_list_is_not_an_evidence_gap() -> None:
    assert evidence_gap([]) is False


# ------------------------------------------------------------------- edge mapping


@pytest.mark.parametrize(
    ("next_action", "route"),
    [
        ("draft", "draft_pei"),
        ("retrieve_repair", "rewrite_query"),
        ("assemble", "assemble"),
    ],
)
def test_route_after_repair_maps_the_persisted_action(
    next_action: str, route: str
) -> None:
    s = state(next_action=next_action)

    assert route_after_repair(s) == route


def test_route_after_repair_does_not_mutate_state() -> None:
    s = state(
        next_action="retrieve_repair",
        retry_count=1,
        repair_retrievals=0,
        failure_packets=[packet()],
    )
    before = s.model_dump()

    route_after_repair(s)
    repair_plan(s, load_preset("lite"))

    assert s.model_dump() == before
