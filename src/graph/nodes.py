"""Graph nodes (spec.md §13.2). Each node returns a partial state dict.

``draft_pei`` is the first node: one structured call, per-claim parsing, and the retry
merge of fresh claims against the locked ones. It never mutates a locked claim, never
touches ``retry_count`` (routing owns that), and never re-asks the model — an envelope
failure consumes exactly one graph retry as one ``ENVELOPE_UNPARSEABLE`` packet.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Literal

from config import AppConfig
from constants import FALLBACK_TEXT
from errors import RetrievalBudgetExceeded, SchemaViolation
from graph.assembly import assemble_answer
from graph.claims import claim_fingerprint, dedupe_by_fingerprint
from graph.draft_validation import parse_draft
from graph.routing import repair_update
from llm.structured import TokenUsage, collect_usage, structured_call
from models import (
    AtomicClaim,
    ExitReason,
    FailurePacket,
    FieldTruncation,
    ParentChunk,
    PEIDraftOutput,
    QueryRewriteOutput,
    SchemaCode,
    Telemetry,
    TraceEvent,
)
from prompts import render
from retrieval.service import Retriever
from state import RAGState
from timing import clock_s, ms_since, ms_since_stamp
from verification.funnel import run_funnel


def draft_pei(
    state: RAGState,
    cfg: AppConfig,
    *,
    release_torch: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Produce one draft attempt, parsed per claim and merged against the locked claims.

    ``release_torch`` runs first: the reranker and the NLI classifier are freed so the
    drafter is not competing with torch for RAM (spec.md §3.3).
    """
    start = clock_s()
    if release_torch is not None:
        release_torch()
    attempt = state.draft_attempts + 1
    system = render(
        "pei_drafter",
        max_claims=str(cfg.limits.max_claims_per_draft),
        schema=json.dumps(PEIDraftOutput.model_json_schema(), indent=2),
    )
    user = render(
        "pei_drafter_user",
        question=state.query,
        evidence_blocks=_evidence_blocks(state),
        retry_block=_retry_block(state, cfg),
    )

    try:
        with collect_usage() as usage:
            raw = structured_call(
                role="drafter",
                schema=PEIDraftOutput,
                system=system,
                user=user,
                cfg=cfg,
                validate=None,
            )
        parsed = parse_draft(raw, set(state.selected_parent_ids), cfg)
    except SchemaViolation as exc:
        packet = _envelope_packet(str(exc))
        return _result(
            state,
            None,
            [packet],
            [],
            raw_claims=0,
            duplicates=0,
            attempt=attempt,
            elapsed_ms=ms_since(start),
            usage=usage,
        )

    if parsed.draft is None:  # unreachable: envelope failure is the only None path
        raise SchemaViolation("parse_draft returned no draft without raising")

    fresh = _drop_locked_duplicates(parsed.draft.claims, state)
    kept_ids = {claim.claim_id for claim in fresh}
    truncations = [t for t in parsed.truncations if t.claim_id in kept_ids]
    draft = PEIDraftOutput(
        claims=fresh, unanswerable_aspects=parsed.draft.unanswerable_aspects
    )

    return _result(
        state,
        draft,
        parsed.packets,
        truncations,
        raw_claims=parsed.raw_claim_count,
        duplicates=len(parsed.draft.claims) - len(fresh),
        attempt=attempt,
        elapsed_ms=ms_since(start),
        usage=usage,
    )


def _drop_locked_duplicates(
    claims: list[AtomicClaim], state: RAGState
) -> list[AtomicClaim]:
    """Remove fresh claims whose fingerprint is already locked — silently, no packet.

    The model is told not to re-emit a verified claim; this is the engine not trusting it
    (spec.md §10.3). Dropping is silent because a duplicate is not a defect the model can
    repair: the claim it duplicates is already in the answer.
    """
    locked = {claim_fingerprint(claim) for claim in state.locked_claims}
    return [claim for claim in claims if claim_fingerprint(claim) not in locked]


def _evidence_blocks(state: RAGState) -> str:
    parents: list[ParentChunk] = [
        state.parents_by_id[parent_id]
        for parent_id in state.selected_parent_ids
        if parent_id in state.parents_by_id
    ]
    blocks = []
    for parent in parents:
        section = " > ".join(parent.heading_path)
        blocks.append(
            f'<<<EVIDENCE parent_id="{parent.parent_id}" doc="{parent.title}" '
            f'section="{section}">>>\n'
            f"{parent.text}\n"
            f'<<<END parent_id="{parent.parent_id}">>>'
        )
    return "\n\n".join(blocks)


def _retry_block(state: RAGState, cfg: AppConfig) -> str:
    """Empty on the first attempt; on retries names the rejects and the locked claims."""
    if state.draft_attempts == 0:
        return ""
    packets = [packet.model_dump(mode="json") for packet in state.failure_packets]
    locked = [claim.model_dump(mode="json") for claim in state.locked_claims]
    return render(
        "pei_drafter_retry",
        attempt=str(state.draft_attempts + 1),
        max_attempts=str(1 + cfg.limits.max_retries),
        packets_json=json.dumps(packets, indent=2, ensure_ascii=False),
        locked_claims_json=json.dumps(locked, indent=2, ensure_ascii=False),
    )


def _envelope_packet(detail: str) -> FailurePacket:
    return FailurePacket(
        claim_id="draft",
        origin="SCHEMA",
        code=SchemaCode.ENVELOPE_UNPARSEABLE.value,
        detail=detail[:400],
        repairable=True,
        repair_hint="Return a JSON object with a claims list, matching the schema exactly.",
    )


def _result(
    state: RAGState,
    draft: PEIDraftOutput | None,
    packets: list[FailurePacket],
    truncations: list[FieldTruncation],
    *,
    raw_claims: int,
    duplicates: int,
    attempt: int,
    elapsed_ms: float,
    usage: TokenUsage,
) -> dict[str, Any]:
    merged = {key: list(value) for key, value in state.truncations.items()}
    for truncation in truncations:
        merged.setdefault(truncation.claim_id, []).append(truncation)

    telemetry = _fold_telemetry(state.telemetry, usage, llm_calls=1)
    event = TraceEvent(
        node="draft_pei",
        action="draft",
        detail={
            "attempt": attempt,
            "raw_claims": raw_claims,
            "accepted_claims": len(draft.claims) if draft is not None else 0,
            "locked_duplicates": duplicates,
            "packets": len(packets),
            "truncations": len(truncations),
        },
        elapsed_ms=elapsed_ms,
    )
    return {
        "draft": draft,
        "draft_attempts": attempt,
        "unanswerable_aspects": draft.unanswerable_aspects if draft is not None else [],
        "failure_packets": packets,
        "truncations": merged,
        "telemetry": telemetry,
        "trace": [event],
    }


def verify_claims(state: RAGState, cfg: AppConfig) -> dict[str, Any]:
    """Run the funnel over this attempt and fold its outcome into the state (spec.md §12.1).

    Verification packets are appended to the draft's own SCHEMA packets: the funnel never
    saw the claims the parser dropped, and losing those packets would make a malformed
    claim look like a clean attempt.
    """
    start = clock_s()
    claims = state.draft.claims if state.draft is not None else []
    with collect_usage() as usage:
        outcome = run_funnel(claims, state.parents_by_id, state.query, cfg)
    a_pass = [
        claim
        for claim, result in zip(claims, outcome.gate_a, strict=True)
        if result.passed
    ]
    b_pass = [
        claim
        for claim, result in zip(a_pass, outcome.gate_b, strict=True)
        if result.passed
    ]
    if len(b_pass) != len(outcome.gate_c):
        raise ValueError(
            f"{len(b_pass)} B-passing claims but {len(outcome.gate_c)} C verdicts; "
            "positional binding would be wrong"
        )
    packets = [*state.failure_packets, *outcome.packets]
    telemetry = _fold_telemetry(
        state.telemetry,
        usage,
        llm_calls=len(outcome.gate_c),
        gate_a_ms=outcome.gate_a_ms,
        gate_b_ms=outcome.gate_b_ms,
        gate_c_ms=outcome.gate_c_ms,
    )
    event = TraceEvent(
        node="verify_claims",
        action="verify",
        detail={
            "claims": len(claims),
            "passed_a": outcome.claims_passed_a,
            "passed_b": outcome.claims_passed_b,
            "locked": len(outcome.locked),
            "packets": len(packets),
        },
        elapsed_ms=ms_since(start),
    )
    # Keyed by fingerprint, not the model id: drafter ids restart at c01 every attempt,
    # so two different points can share an id. A locked claim's original verification
    # must not be rewritten by a redraft; an entry for a point that was not locked is
    # replaced by the retry's result for the same fingerprint.
    locked_keys = {claim_fingerprint(claim) for claim in state.locked_claims}
    return {
        "gate_a": {
            **{
                claim_fingerprint(claim): result
                for claim, result in zip(claims, outcome.gate_a, strict=True)
            },
            **{key: value for key, value in state.gate_a.items() if key in locked_keys},
        },
        "gate_b": {
            **{
                claim_fingerprint(claim): result
                for claim, result in zip(a_pass, outcome.gate_b, strict=True)
            },
            **{key: value for key, value in state.gate_b.items() if key in locked_keys},
        },
        "gate_c": {
            **{
                claim_fingerprint(claim): verdict
                for claim, verdict in zip(b_pass, outcome.gate_c, strict=True)
            },
            **{key: value for key, value in state.gate_c.items() if key in locked_keys},
        },
        "locked_claims": dedupe_by_fingerprint([*state.locked_claims, *outcome.locked]),
        "attempt_locked_count": len(outcome.locked),
        "failure_packets": packets,
        "telemetry": telemetry,
        "trace": [event],
    }


def repair_route(state: RAGState, cfg: AppConfig) -> dict[str, Any]:
    """Apply the pure repair plan: spend the counters, persist next_action (spec.md §12.2)."""
    start = clock_s()
    update = repair_update(state, cfg)
    retry_after = update.get("retry_count", state.retry_count)
    event = TraceEvent(
        node="repair_route",
        action="route",
        detail={"next_action": update["next_action"], "retry_count": retry_after},
        elapsed_ms=ms_since(start),
    )
    return {**update, "trace": [event]}


def assemble(state: RAGState, cfg: AppConfig) -> dict[str, Any]:
    """Render the deterministic answer; no model call (spec.md §12.3)."""
    start = clock_s()
    answer, reason = assemble_answer(state)
    event = TraceEvent(
        node="assemble",
        action="assemble",
        detail={"claims": len(state.locked_claims), "exit_reason": reason.value},
        elapsed_ms=ms_since(start),
    )
    telemetry = _fold_telemetry(state.telemetry, total_ms=_total_ms(state))
    return {
        "final_answer": answer,
        "exit_reason": reason,
        "telemetry": telemetry,
        "trace": [event],
    }



def retrieve(state: RAGState, cfg: AppConfig, retriever: Retriever) -> dict[str, Any]:
    """Run one retrieval pass and adopt its band, window and parents (spec.md §9)."""
    if state.retrieval_passes >= cfg.limits.max_retrieval_passes:
        raise RetrievalBudgetExceeded(
            f"retrieval pass {state.retrieval_passes + 1} exceeds "
            f"max_retrieval_passes={cfg.limits.max_retrieval_passes}"
        )
    start = clock_s()
    queries = state.active_queries or [state.query]
    result = retriever.retrieve(queries, state.key_terms)
    elapsed_ms = ms_since(start)
    parents = {parent.parent_id: parent for parent in result.parents}
    event = TraceEvent(
        node="retrieve",
        action="retrieve",
        detail={
            "pass": state.retrieval_passes + 1,
            "mode": state.retrieval_mode,
            "band": result.band,
            "top_score": result.top_score,
            "candidates": len(result.candidates),
            "parents": len(result.selected_parent_ids),
        },
        elapsed_ms=elapsed_ms,
    )
    telemetry = _fold_telemetry(state.telemetry, retrieval_ms=elapsed_ms)
    return {
        "active_queries": queries,
        "retrieval_passes": state.retrieval_passes + 1,
        "top_score": result.top_score,
        "band": result.band,
        "candidates": result.candidates,
        "selected_parent_ids": result.selected_parent_ids,
        # Keep earlier parents so a locked claim's citation still resolves in assembly.
        "parents_by_id": {**state.parents_by_id, **parents},
        "telemetry": telemetry,
        "trace": [event],
    }


def rewrite_query(state: RAGState, cfg: AppConfig) -> dict[str, Any]:
    """Rewrite the active queries once (spec.md §7.2, §13.2).

    The rewriter sees band, score and three truncated child previews — never full parent
    text, so it cannot write a query containing the answer. Unlike ``draft_pei`` this does
    not release the cross-encoder: the retrieval it triggers needs it back immediately.
    """
    ceiling = cfg.limits.max_confidence_rewrites + cfg.limits.max_repair_retrievals
    if state.rewrite_count >= ceiling:
        raise RetrievalBudgetExceeded(f"rewrite budget of {ceiling} exhausted")

    start = clock_s()
    system = render(
        "query_rewriter",
        schema=json.dumps(QueryRewriteOutput.model_json_schema(), indent=2),
    )
    user = render(
        "query_rewriter_user",
        query=state.query,
        band=state.band,
        score=f"{state.top_score:.4f}",
        previews=_previews(state),
    )
    with collect_usage() as usage:
        output = structured_call(
            role="rewriter",
            schema=QueryRewriteOutput,
            system=system,
            user=user,
            cfg=cfg,
        )
    mode: Literal["repair", "rewrite"] = (
        "repair" if state.retrieval_mode == "repair_pending" else "rewrite"
    )
    telemetry = _fold_telemetry(state.telemetry, usage, llm_calls=1)
    event = TraceEvent(
        node="rewrite_query",
        action="rewrite",
        detail={
            "queries": len(output.queries),
            "key_terms": len(output.key_terms),
            "strategy": output.strategy,
            "mode": mode,
        },
        elapsed_ms=ms_since(start),
    )
    return {
        "active_queries": output.queries,
        "key_terms": output.key_terms,
        "rewrite_count": state.rewrite_count + 1,
        "retrieval_mode": mode,
        "telemetry": telemetry,
        "trace": [event],
    }


def safe_fallback(state: RAGState, cfg: AppConfig) -> dict[str, Any]:
    """The first-pass HARD_LOW exit: no rewrite, no draft, 0 LLM calls."""
    start = clock_s()
    event = TraceEvent(
        node="safe_fallback",
        action="fallback",
        detail={"top_score": state.top_score, "llm_calls": state.telemetry.llm_calls},
        elapsed_ms=ms_since(start),
    )
    telemetry = _fold_telemetry(state.telemetry, total_ms=_total_ms(state))
    return {
        "final_answer": FALLBACK_TEXT,
        "exit_reason": ExitReason.INSUFFICIENT_RETRIEVAL,
        "telemetry": telemetry,
        "trace": [event],
    }


def _fold_telemetry(
    telemetry: Telemetry,
    usage: TokenUsage | None = None,
    *,
    llm_calls: int = 0,
    gate_a_ms: float = 0.0,
    gate_b_ms: float = 0.0,
    gate_c_ms: float = 0.0,
    retrieval_ms: float = 0.0,
    total_ms: float | None = None,
) -> Telemetry:
    """Return a copy with this phase's calls, tokens and durations added in.

    One place owns the accumulation for every node, so a new field cannot be bumped in
    draft but forgotten in verify, and none of the sums is rounded twice.
    """
    prompt = usage.prompt_tokens if usage is not None else 0
    completion = usage.completion_tokens if usage is not None else 0
    return telemetry.model_copy(
        update={
            "llm_calls": telemetry.llm_calls + llm_calls,
            "prompt_tokens_est": telemetry.prompt_tokens_est + prompt,
            "completion_tokens_est": telemetry.completion_tokens_est + completion,
            "gate_a_ms": round(telemetry.gate_a_ms + gate_a_ms, 3),
            "gate_b_ms": round(telemetry.gate_b_ms + gate_b_ms, 3),
            "gate_c_ms": round(telemetry.gate_c_ms + gate_c_ms, 3),
            "retrieval_ms": round(telemetry.retrieval_ms + retrieval_ms, 3),
            "total_ms": total_ms if total_ms is not None else telemetry.total_ms,
        }
    )


def _total_ms(state: RAGState) -> float:
    """Monotonic ms since the caller stamped ``request_started_ms``; 0.0 if unstamped."""
    if state.request_started_ms <= 0.0:
        return 0.0
    return ms_since_stamp(state.request_started_ms)


def _previews(state: RAGState) -> str:
    if not state.candidates:
        return "(none)"
    lines = [
        f"{index}. [child_id={candidate.child_id}] {candidate.text[:300]}"
        for index, candidate in enumerate(state.candidates[:3], 1)
    ]
    return "\n".join(lines)
