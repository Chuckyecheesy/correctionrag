"""Deterministic assembly (spec.md §12.3).

No model call belongs here. Every emitted sentence is a verified ``point`` or
``interpretation``; the only transformations are layout, collapsing two sources that state
the same fact, the paraphrase marker, and ``abridge``, which cuts at a word boundary and
never rewrites. "Polish the answer" is how the failure mode this project exists to remove
gets reintroduced.
"""

from __future__ import annotations

from urllib.parse import quote

from constants import FALLBACK_TEXT
from graph.claims import claim_fingerprint, squash
from graph.routing import blocking_packets
from models import AtomicClaim, ExitReason
from state import RAGState

PARAPHRASE_MARKER = " (≈ paraphrase)"
ABRIDGE_CHARS = 220


def abridge(text: str, limit: int = ABRIDGE_CHARS) -> str:
    """Shorten at a word boundary and mark the cut; never reword."""
    if len(text) <= limit:
        return text
    # Reserve the ellipsis inside the limit: appending it afterwards produced limit+1.
    cut = text[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{cut}…" if cut else text[: limit - 1] + "…"


def highlight_url(url: str, quote_text: str) -> str:
    """Add a browser text-fragment directive that highlights ``quote_text`` on the page.

    The quote is percent-encoded so spaces become ``%20`` and punctuation cannot break
    the directive. An existing fragment keeps its anchor before ``:~:text=``. The
    directive is built from the verified quote only; it never asks the network anything.
    """
    if not quote_text:
        return url
    directive = f":~:text={quote(quote_text, safe='')}"
    base, separator, fragment = url.partition("#")
    if separator and fragment:
        return f"{base}#{fragment}{directive}"
    return f"{base}#{directive}"


def _fact_key(claim: AtomicClaim) -> tuple[str, str]:
    """Identity of a printed fact: the point plus the interpretation, normalised."""
    return (squash(claim.point).casefold(), squash(claim.interpretation).casefold())


def _distinct_facts(state: RAGState) -> list[tuple[AtomicClaim, list[str], bool]]:
    """One entry per printed fact, with every parent that verified it and its marker.

    Two chunks from different documents can carry the same sentence. Both claims were
    verified and both stay in the state, but printing the fact twice reads as two findings,
    so the bullet is emitted once and the citation names both parents (spec.md §12.3).
    ``exact`` is true only when every merged claim had a verbatim quote.
    """
    order: list[tuple[str, str]] = []
    representative: dict[tuple[str, str], AtomicClaim] = {}
    parents: dict[tuple[str, str], list[str]] = {}
    exact: dict[tuple[str, str], bool] = {}
    for claim in state.locked_claims:
        key = _fact_key(claim)
        if key not in representative:
            order.append(key)
            representative[key] = claim
            parents[key] = []
            exact[key] = True
        if claim.parent_id not in parents[key]:
            parents[key].append(claim.parent_id)
        gate_a = state.gate_a.get(claim_fingerprint(claim))
        exact[key] = exact[key] and gate_a is not None and gate_a.quote_match == "EXACT"
    return [(representative[key], parents[key], exact[key]) for key in order]


def assemble_answer(state: RAGState) -> tuple[str, ExitReason]:
    """Render the verified answer, or the exact fallback when nothing survived."""
    locked = state.locked_claims
    drafted = _drafted_total(state)
    # Only failures still unresolved at assembly count: a repaired retry is not partial.
    failed_count = len(blocking_packets(state))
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
    # Engine identity, not the model id: drafter ids repeat across attempts.
    for index, (claim, parent_ids, exact) in enumerate(_distinct_facts(state), 1):
        marker = "" if exact else PARAPHRASE_MARKER
        citation = ", ".join(parent_ids)
        lines.append(f"{index}. {claim.point} {claim.interpretation} [{citation}]")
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
    quotes_by_parent: dict[str, str] = {}
    for claim in locked:
        quotes_by_parent.setdefault(claim.parent_id, claim.quote)
    for parent_id in dict.fromkeys(claim.parent_id for claim in locked):
        parent = state.parents_by_id.get(parent_id)
        title = parent.title if parent is not None else "unknown"
        url = parent.source_url if parent is not None else None
        if url is not None and url.startswith(("http://", "https://")):
            link = highlight_url(url, quotes_by_parent.get(parent_id, ""))
            lines.append(f"- [{parent_id}] [{title}]({link})")
        else:
            lines.append(f"- [{parent_id}] {title}")
    lines.append("")

    reason = ExitReason.PARTIAL_VERIFIED if failed_count else ExitReason.VERIFIED
    return "\n".join(lines), reason


def _drafted_total(state: RAGState) -> int:
    """Claims drafted across every attempt, from the verify trace.

    A retry attempt drafts fewer claims than the locked total, so counting only the
    current draft produced lines like "2 of 1". A state built outside the graph (unit
    tests) falls back to the current draft.
    """
    totals = [
        int(event.detail.get("claims", 0))
        for event in state.trace
        if event.node == "verify_claims"
    ]
    if totals:
        return sum(totals)
    return len(state.draft.claims) if state.draft is not None else 0
