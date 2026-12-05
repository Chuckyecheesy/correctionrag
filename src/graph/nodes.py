"""Graph nodes (spec.md §13.2). Each node returns a partial state dict.

``draft_pei`` is the first node: one structured call, per-claim parsing, and the retry
merge of fresh claims against the locked ones. It never mutates a locked claim, never
touches ``retry_count`` (routing owns that), and never re-asks the model — an envelope
failure consumes exactly one graph retry as one ``ENVELOPE_UNPARSEABLE`` packet.
"""

from __future__ import annotations

import json
from typing import Any

from config import AppConfig
from errors import SchemaViolation
from graph.assembly import assemble_answer
from graph.claims import claim_fingerprint, dedupe_by_fingerprint
from graph.draft_validation import parse_draft
from graph.routing import repair_update
from llm.structured import structured_call
from models import (
    AtomicClaim,
    CriticVerdict,
    FailurePacket,
    FieldTruncation,
    ParentChunk,
    PEIDraftOutput,
    SchemaCode,
    TraceEvent,
    VerificationOutcome,
)
from prompts import render
from state import RAGState
from verification.funnel import run_funnel


def draft_pei(state: RAGState, cfg: AppConfig) -> dict[str, Any]:
    """Produce one draft attempt, parsed per claim and merged against the locked claims."""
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
        return _result(state, None, [packet], [], raw_claims=0, duplicates=0, attempt=attempt)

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
) -> dict[str, Any]:
    merged = {key: list(value) for key, value in state.truncations.items()}
    for truncation in truncations:
        merged.setdefault(truncation.claim_id, []).append(truncation)

    telemetry = state.telemetry.model_copy(
        update={"llm_calls": state.telemetry.llm_calls + 1}
    )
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
    claims = state.draft.claims if state.draft is not None else []
    outcome = run_funnel(claims, state.parents_by_id, state.query, cfg)
    packets = [*state.failure_packets, *outcome.packets]
    telemetry = state.telemetry.model_copy(
        update={"llm_calls": state.telemetry.llm_calls + len(outcome.gate_c)}
    )
    event = TraceEvent(
        node="verify_claims",
        action="verify",
        detail={
            "claims": len(claims),
            "passed_a": outcome.claims_passed_a,
            "passed_b": outcome.claims_passed_b,
            "locked": len(outcome.locked),
            "failed": len(outcome.failed),
            "packets": len(packets),
        },
    )
    return {
        "gate_a": {**state.gate_a, **{r.claim_id: r for r in outcome.gate_a}},
        "gate_b": {**state.gate_b, **{r.claim_id: r for r in outcome.gate_b}},
        "gate_c": {**state.gate_c, **_verdicts_by_claim(outcome)},
        "locked_claims": dedupe_by_fingerprint([*state.locked_claims, *outcome.locked]),
        "attempt_locked_count": len(outcome.locked),
        "failure_packets": packets,
        "telemetry": telemetry,
        "trace": [event],
    }


def repair_route(state: RAGState, cfg: AppConfig) -> dict[str, Any]:
    """Apply the pure repair plan: spend the counters, persist next_action (spec.md §12.2)."""
    update = repair_update(state, cfg)
    retry_after = update.get("retry_count", state.retry_count)
    event = TraceEvent(
        node="repair_route",
        action="route",
        detail={"next_action": update["next_action"], "retry_count": retry_after},
    )
    return {**update, "trace": [event]}


def assemble(state: RAGState, cfg: AppConfig) -> dict[str, Any]:
    """Render the deterministic answer; no model call (spec.md §12.3)."""
    answer, reason = assemble_answer(state)
    event = TraceEvent(
        node="assemble",
        action="assemble",
        detail={"claims": len(state.locked_claims), "exit_reason": reason.value},
    )
    return {"final_answer": answer, "exit_reason": reason, "trace": [event]}


def _verdicts_by_claim(outcome: VerificationOutcome) -> dict[str, CriticVerdict]:
    """Bind C verdicts to ids: the outcome stores them as a bare, B-order list."""
    passed_ids = [result.claim_id for result in outcome.gate_b if result.passed]
    if len(passed_ids) != len(outcome.gate_c):
        raise ValueError(
            f"{len(passed_ids)} B-passing claims but {len(outcome.gate_c)} C verdicts; "
            "positional binding would be wrong"
        )
    return dict(zip(passed_ids, outcome.gate_c, strict=True))
