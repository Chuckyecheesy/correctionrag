"""Deterministic assembly (spec.md §12.3).

No model call belongs here. Every emitted sentence is a verified ``point`` or
``interpretation``; the only transformations are layout, the paraphrase marker, and
``abridge``, which cuts at a word boundary and never rewrites. "Polish the answer" is how
the failure mode this project exists to remove gets reintroduced.
"""

from __future__ import annotations

from constants import FALLBACK_TEXT
from models import ExitReason
from state import RAGState

PARAPHRASE_MARKER = " (≈ paraphrase)"
ABRIDGE_CHARS = 220


def abridge(text: str, limit: int = ABRIDGE_CHARS) -> str:
    """Shorten at a word boundary and mark the cut; never reword."""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{cut}…" if cut else text[:limit] + "…"


def assemble_answer(state: RAGState) -> tuple[str, ExitReason]:
    """Render the verified answer, or the exact fallback when nothing survived."""
    locked = state.locked_claims
    drafted, failed_count = _attempt_totals(state)
    if not locked:
        # A repair-retrieval request that never got better evidence is a retrieval gap,
        # not a wording defeat (spec.md §12.4).
        retrieval_gap = state.band == "HARD_LOW" or state.next_action == "retrieve_repair"
        reason = (
            ExitReason.INSUFFICIENT_RETRIEVAL
            if retrieval_gap
            else ExitReason.VERIFICATION_FAILED
        )
        return FALLBACK_TEXT, reason

    lines = ["## Verified answer", ""]
    for index, claim in enumerate(locked, 1):
        gate_a = state.gate_a.get(claim.claim_id)
        exact = gate_a is not None and gate_a.quote_match == "EXACT"
        marker = "" if exact else PARAPHRASE_MARKER
        lines.append(f"{index}. {claim.point} {claim.interpretation} [{claim.parent_id}]")
        lines.append(f"   > {abridge(claim.quote)}{marker}  (note {index})")
        lines.append("")

    if state.unanswerable_aspects:
        lines.append("### Not covered by the sources")
        lines.extend(f"- {aspect}" for aspect in state.unanswerable_aspects)
        lines.append("")

    lines.append("### Verification")
    lines.append(f"- {len(locked)} of {drafted} drafted points survived all three gates.")
    if failed_count and locked:
        lines.append(
            "- **Partial coverage:** the retry budget was exhausted; "
            f"{failed_count} point(s) failed verification and were removed."
        )
    lines.append("")

    lines.append("### Sources")
    for parent_id in dict.fromkeys(claim.parent_id for claim in locked):
        parent = state.parents_by_id.get(parent_id)
        title = parent.title if parent is not None else "unknown"
        lines.append(f"- [{parent_id}] {title}")
    lines.append("")

    reason = ExitReason.PARTIAL_VERIFIED if failed_count else ExitReason.VERIFIED
    return "\n".join(lines), reason


def _attempt_totals(state: RAGState) -> tuple[int, int]:
    """Claims drafted and rejected across every attempt, from the verify trace.

    A retry attempt drafts fewer claims than the locked total, so counting only the
    current draft produced lines like "2 of 1". The trace is the per-attempt record; a
    state built outside the graph (unit tests) falls back to the current draft.
    """
    drafted = 0
    failed = 0
    saw_verify = False
    for event in state.trace:
        if event.node != "verify_claims":
            continue
        saw_verify = True
        drafted += int(event.detail.get("claims", 0))
        failed += int(event.detail.get("failed", 0))
    if saw_verify:
        return drafted, failed
    current = len(state.draft.claims) if state.draft is not None else 0
    return current, len(state.failure_packets)
