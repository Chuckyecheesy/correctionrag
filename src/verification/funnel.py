"""The three-gate funnel: A -> B -> C (spec.md §11.5).

Gate A runs over **every** claim, even after an earlier one has failed, because the retry
needs the packets from all of them at once. Gate B then sees only A-passing claims and
Gate C only B-passing claims — the short-circuit is the point: a claim that cannot be
quoted verbatim must never spend a critic call.

``VerificationOutcome.locked`` is the only list that may reach assembly. Every other list
here exists for diagnostics and routing, and a claim that is not in ``locked`` was not
verified by all three gates.
"""

from __future__ import annotations

import re

from config import AppConfig
from constants import MODALITY_TERMS
from models import (
    AtomicClaim,
    FailurePacket,
    GateAResult,
    GateBResult,
    ParentChunk,
    VerificationOutcome,
)
from timing import clock_s, ms_since
from verification import critic_agent, nli_gate
from verification.deterministic import gate_a

A_REPAIR_HINT = (
    "Copy a verbatim span from the parent, and every number and name exactly, "
    "or drop the claim."
)
B_REPAIR_HINT = (
    "Keep the quote's modality words in the point, narrow the point until the quote "
    "alone proves it, or drop the claim."
)


def run_funnel(
    claims: list[AtomicClaim],
    parents_by_id: dict[str, ParentChunk],
    question: str,
    cfg: AppConfig,
) -> VerificationOutcome:
    """Verify each claim through A, B and C; lock only claims that pass all three."""
    a_start = clock_s()
    a_results = [_gate_a(claim, parents_by_id, cfg) for claim in claims]
    gate_a_ms = ms_since(a_start)
    a_pass = [claim for claim, result in zip(claims, a_results, strict=True) if result.passed]

    # An empty draft must not load the NLI model to score zero pairs. The cold reload
    # after ``release_torch_models`` runs here, outside the timed window: ``gate_b_ms``
    # measures scoring, not model loading (spec.md §5).
    if a_pass:
        nli_gate.get_nli(cfg)
    b_start = clock_s()
    b_results = nli_gate.score_claims(a_pass, cfg) if a_pass else []
    gate_b_ms = ms_since(b_start)
    b_pass = [
        claim for claim, result in zip(a_pass, b_results, strict=True) if result.passed
    ]

    c_start = clock_s()
    verdicts, c_packets = critic_agent.audit(
        b_pass,
        question,
        parents_by_id,
        {result.claim_id: result for result in a_results},
        cfg,
    )
    gate_c_ms = ms_since(c_start)

    locked = [claim for claim in b_pass if verdicts[claim.claim_id].status == "PASS"]
    locked_ids = {claim.claim_id for claim in locked}

    packets = [
        _a_packet(claim, result)
        for claim, result in zip(claims, a_results, strict=True)
        if not result.passed
    ] + [
        _b_packet(claim, result)
        for claim, result in zip(a_pass, b_results, strict=True)
        if not result.passed
    ] + c_packets

    return VerificationOutcome(
        locked=locked,
        failed=[claim for claim in claims if claim.claim_id not in locked_ids],
        gate_a=a_results,
        gate_b=b_results,
        # The contract stores verdicts as a bare list; it is aligned to b_pass, not to
        # every claim. Callers that need the binding must use the id-keyed `verdicts`.
        gate_c=[verdicts[claim.claim_id] for claim in b_pass],
        packets=packets,
        claims_drafted=len(claims),
        claims_passed_a=len(a_pass),
        claims_passed_b=len(b_pass),
        gate_a_ms=gate_a_ms,
        gate_b_ms=gate_b_ms,
        gate_c_ms=gate_c_ms,
    )


def _gate_a(
    claim: AtomicClaim, parents_by_id: dict[str, ParentChunk], cfg: AppConfig
) -> GateAResult:
    """Gate A needs the cited parent; a missing one is a wiring bug, not a verdict."""
    try:
        parent = parents_by_id[claim.parent_id]
    except KeyError:
        raise ValueError(f"Gate A has no parent chunk for {claim.parent_id}") from None
    return gate_a(claim, parent, cfg)


def _a_packet(claim: AtomicClaim, result: GateAResult) -> FailurePacket:
    if not result.failures:
        raise ValueError(f"Gate A failed {claim.claim_id} without recording a failure")
    return FailurePacket(
        claim_id=claim.claim_id,
        origin="A",
        code=result.failures[0].code.value,
        detail=_clip("; ".join(failure.detail for failure in result.failures), 400),
        evidence_missing=result.evidence_missing,
        repairable=True,
        repair_hint=A_REPAIR_HINT,
    )


def dropped_modalities(quote: str, point: str) -> list[str]:
    """Modality terms present in the quote but absent from the point.

    A dropped hedge strengthens the point and can push an otherwise faithful claim below
    the Gate B entailment threshold. Naming the term gives the retry packet a concrete
    repair instead of a vague instruction to rewrite (spec.md §11.3).
    """
    missing: list[str] = []
    for term in MODALITY_TERMS:
        if _mentions(quote, term) and not _mentions(point, term):
            missing.append(term)
    return missing


def _mentions(text: str, term: str) -> bool:
    pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _b_packet(claim: AtomicClaim, result: GateBResult) -> FailurePacket:
    missing = dropped_modalities(claim.quote, claim.point)
    detail = (
        f"entailment {result.entailment:.3f}, "
        f"contradiction {result.contradiction:.3f}"
    )
    hint = B_REPAIR_HINT
    if missing:
        named = ", ".join(f'"{term}"' for term in missing)
        detail += f"; quote modality dropped from point: {named}"
        hint = (
            f"Keep the quote's modality {named} in the point, narrow the point until "
            "the quote alone proves it, or drop the claim."
        )
    return FailurePacket(
        claim_id=claim.claim_id,
        origin="B",
        code=result.code,
        detail=_clip(detail, 400),
        evidence_missing=False,  # wording problem: a different parent would not help
        repairable=True,
        repair_hint=_clip(hint, 300),
    )


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."
