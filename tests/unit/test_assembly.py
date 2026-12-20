"""Assembly is deterministic and quotes only verified claims (spec.md §12.3)."""

from __future__ import annotations

from urllib.parse import quote

from constants import FALLBACK_TEXT
from graph.assembly import abridge, assemble_answer, highlight_url
from graph.claims import claim_fingerprint
from models import (
    AtomicClaim,
    ExitReason,
    FailurePacket,
    GateAResult,
    ParentChunk,
    PEIDraftOutput,
    TraceEvent,
)
from state import RAGState

P1 = "p_000000000001"
QUOTE = "Revenue grew 21% in 2021 across every region."
POINT = "Revenue grew 21% in 2021."
INTERPRETATION = "Revenue rose across the region last year."


def make_claim(quote: str = QUOTE) -> AtomicClaim:
    return AtomicClaim.model_validate(
        {
            "claim_id": "c01",
            "point": POINT,
            "evidence": [{"parent_id": P1, "exact_quote": quote}],
            "interpretation": INTERPRETATION,
        }
    )


def make_parent(parent_id: str = P1, title: str = "Annual report") -> ParentChunk:
    return ParentChunk(
        parent_id=parent_id,
        doc_id="d_0123456789ab",
        title=title,
        heading_path=["Results", "Revenue"],
        text=QUOTE,
        token_count=20,
        ordinal=0,
    )


def make_gate_a(quote_match: str = "EXACT") -> GateAResult:
    return GateAResult(
        claim_id="c01",
        passed=True,
        quote_match=quote_match,
        partial_ratio=100.0 if quote_match == "EXACT" else 99.0,
    )


def packet() -> FailurePacket:
    return FailurePacket(
        claim_id="c02",
        origin="C",
        code="CAUSAL_LEAP",
        detail="It implies causation.",
        repair_hint="Weaken the claim.",
    )


def make_state(
    *,
    locked: list[AtomicClaim] | None = None,
    gate_a: dict[str, GateAResult] | None = None,
    packets: list[FailurePacket] | None = None,
    aspects: list[str] | None = None,
    band: str = "HIGH",
    trace: list[TraceEvent] | None = None,
) -> RAGState:
    claim = make_claim()
    return RAGState.model_validate(
        {
            "query": "What was revenue growth?",
            "band": band,
            "parents_by_id": {P1: make_parent()},
            "draft": PEIDraftOutput(claims=[claim]),
            "locked_claims": [claim] if locked is None else locked,
            "gate_a": gate_a
            if gate_a is not None
            else {claim_fingerprint(claim): make_gate_a()},
            "failure_packets": packets or [],
            "unanswerable_aspects": aspects or [],
            "trace": trace or [],
        }
    )


def test_verified_answer_has_no_intro_and_cites_the_parent() -> None:
    answer, reason = assemble_answer(make_state())

    assert reason is ExitReason.VERIFIED
    assert answer.startswith("## Verified answer\n\n")
    assert f"1. {POINT} {INTERPRETATION} [{P1}]" in answer
    assert f"> {QUOTE}  (note 1)" in answer
    assert "(≈ paraphrase)" not in answer
    assert "- 1 of 1 drafted points survived all three gates." in answer
    assert f"- [{P1}] Annual report" in answer


def test_url_parent_is_rendered_as_a_clickable_source_link_with_highlight() -> None:
    url = "https://docs.example.com/retention"
    encoded = quote(QUOTE, safe="")
    state = make_state()
    state.parents_by_id[P1] = make_parent().model_copy(
        update={"source_url": url}
    )

    answer, reason = assemble_answer(state)

    assert reason is ExitReason.VERIFIED
    assert f"- [{P1}] [Annual report]({url}#:~:text={encoded})" in answer
    assert f"[{P1}]" in answer  # the claim citation stays engine-owned


def test_highlight_url_encodes_the_quote_and_keeps_an_existing_fragment() -> None:
    quote_text = "Revenue grew 21% in 2021, across every region."

    assert highlight_url("https://example.com/a", quote_text) == (
        "https://example.com/a#:~:text=Revenue%20grew%2021%25%20in%202021%2C%20"
        "across%20every%20region."
    )
    assert highlight_url("https://example.com/a#results", quote_text) == (
        "https://example.com/a#results:~:text=Revenue%20grew%2021%25%20in%202021%2C%20"
        "across%20every%20region."
    )
    assert highlight_url("https://example.com/a", "") == "https://example.com/a"


def test_non_http_source_url_is_not_rendered_as_a_link() -> None:
    state = make_state()
    state.parents_by_id[P1] = make_parent().model_copy(
        update={"source_url": "javascript:alert(1)"}
    )

    answer, _ = assemble_answer(state)

    assert f"- [{P1}] Annual report" in answer
    assert "javascript:" not in answer


def test_fuzzy_quote_is_marked_as_a_paraphrase() -> None:
    answer, _ = assemble_answer(make_state(gate_a={"c01": make_gate_a("FUZZY")}))

    assert "(≈ paraphrase)  (note 1)" in answer


def test_duplicate_model_ids_keep_separate_gate_markers() -> None:
    """Two attempts can both name their claim c01. Keying by model id would reuse attempt
    one's EXACT marker for attempt two's fuzzy quote and hide the paraphrase."""
    fuzzy = AtomicClaim.model_validate(
        {
            "claim_id": "c01",
            "point": "Costs fell in every region.",
            "evidence": [
                {"parent_id": P1, "exact_quote": "Costs fell across every region last year."}
            ],
            "interpretation": "Costs declined across the region.",
        }
    )
    state = make_state(
        locked=[make_claim(), fuzzy],
        gate_a={
            claim_fingerprint(make_claim()): make_gate_a("EXACT"),
            claim_fingerprint(fuzzy): make_gate_a("FUZZY"),
        },
    )

    answer, _ = assemble_answer(state)

    assert answer.count("(≈ paraphrase)") == 1
    assert "(≈ paraphrase)  (note 2)" in answer
    assert "(≈ paraphrase)  (note 1)" not in answer


def test_the_same_fact_from_two_parents_is_printed_once_and_cited_twice() -> None:
    """The annual report and the quarterly update can both state 21%. One fact, one bullet,
    one paraphrase marker, and both parents in the citation and the source list."""
    second_parent = "p_000000000002"
    first = make_claim()
    second = AtomicClaim.model_validate(
        {
            "claim_id": "c02",
            "point": POINT,
            "evidence": [{"parent_id": second_parent, "exact_quote": QUOTE}],
            "interpretation": INTERPRETATION,
        }
    )
    state = make_state(
        locked=[first, second],
        gate_a={
            claim_fingerprint(first): make_gate_a("EXACT"),
            claim_fingerprint(second): make_gate_a("FUZZY"),
        },
    )
    state.parents_by_id[second_parent] = make_parent(second_parent, "Quarterly update")

    answer, reason = assemble_answer(state)

    assert answer.count(POINT) == 1
    assert f"1. {POINT} {INTERPRETATION} [{P1}, {second_parent}]" in answer
    assert "2." not in answer
    # One member was fuzzy, so the merged fact is not presented as verbatim.
    assert answer.count("(≈ paraphrase)") == 1
    assert f"- [{P1}] Annual report" in answer
    assert f"- [{second_parent}] Quarterly update" in answer
    assert reason is ExitReason.VERIFIED


def test_a_different_interpretation_is_not_collapsed() -> None:
    """Same point, different reading: two verified interpretations are two findings."""
    second_parent = "p_000000000002"
    first = make_claim()
    second = AtomicClaim.model_validate(
        {
            "claim_id": "c02",
            "point": POINT,
            "evidence": [{"parent_id": second_parent, "exact_quote": QUOTE}],
            "interpretation": "Enterprise demand drove the increase.",
        }
    )
    state = make_state(
        locked=[first, second],
        gate_a={
            claim_fingerprint(first): make_gate_a("EXACT"),
            claim_fingerprint(second): make_gate_a("EXACT"),
        },
    )
    state.parents_by_id[second_parent] = make_parent(second_parent, "Quarterly update")

    answer, _ = assemble_answer(state)

    assert answer.count(POINT) == 2
    assert "Enterprise demand drove the increase." in answer


def test_partial_coverage_disclaimer_appears_with_a_rejection() -> None:
    answer, reason = assemble_answer(make_state(packets=[packet()]))

    assert reason is ExitReason.PARTIAL_VERIFIED
    assert "**Partial coverage:**" in answer
    assert "1 point(s) failed verification" in answer


def test_unanswerable_aspects_are_listed_after_the_claims() -> None:
    answer, _ = assemble_answer(make_state(aspects=["Pricing", "Headcount"]))

    assert "### Not covered by the sources" in answer
    assert "- Pricing" in answer
    assert "- Headcount" in answer


def test_totals_span_attempts_so_a_retry_cannot_say_two_of_one() -> None:
    """Attempt 1 locked two claims; attempt 2 drafted one more and failed it."""
    second = AtomicClaim.model_validate(
        {
            "claim_id": "c02",
            "point": "Costs fell in every region.",
            "evidence": [{"parent_id": P1, "exact_quote": QUOTE}],
            "interpretation": "Costs declined across the region.",
        }
    )
    state = make_state(
        locked=[make_claim(), second],
        packets=[packet()],
        trace=[
            TraceEvent(
                node="verify_claims", action="verify", detail={"claims": 2, "failed": 0}
            ),
            TraceEvent(
                node="verify_claims", action="verify", detail={"claims": 1, "failed": 1}
            ),
        ],
    )

    answer, reason = assemble_answer(state)

    assert "- 2 of 3 drafted points survived all three gates." in answer
    assert "1 point(s) failed verification" in answer
    assert "2 of 1" not in answer
    assert reason is ExitReason.PARTIAL_VERIFIED


def test_recovered_retry_is_verified_not_partial() -> None:
    """Attempt 1 locked two claims and lost one; attempt 2 recovered. Nothing is blocked,
    so the answer is complete and must not claim an exhausted retry budget."""
    second = AtomicClaim.model_validate(
        {
            "claim_id": "c02",
            "point": "Costs fell in every region.",
            "evidence": [{"parent_id": P1, "exact_quote": QUOTE}],
            "interpretation": "Costs declined across the region.",
        }
    )
    state = make_state(
        locked=[make_claim(), second],
        packets=[],
        trace=[
            TraceEvent(
                node="verify_claims", action="verify", detail={"claims": 2, "failed": 1}
            ),
            TraceEvent(
                node="verify_claims", action="verify", detail={"claims": 1, "failed": 0}
            ),
        ],
    )

    answer, reason = assemble_answer(state)

    assert reason is ExitReason.VERIFIED
    assert "- 2 of 3 drafted points survived all three gates." in answer
    assert "Partial coverage" not in answer


def test_zero_locked_claims_return_the_exact_fallback() -> None:
    answer, reason = assemble_answer(make_state(locked=[], packets=[packet()]))

    assert answer == FALLBACK_TEXT
    assert reason is ExitReason.VERIFICATION_FAILED


def test_zero_locked_after_a_hard_low_pass_is_insufficient_retrieval() -> None:
    answer, reason = assemble_answer(make_state(locked=[], band="HARD_LOW"))

    assert answer == FALLBACK_TEXT
    assert reason is ExitReason.INSUFFICIENT_RETRIEVAL


def test_abridge_cuts_at_a_word_boundary_without_rewriting() -> None:
    text = " ".join(["evidence"] * 40)

    shortened = abridge(text, 40)

    assert shortened.endswith("…")
    assert len(shortened) <= 41
    assert shortened[:-1] == " ".join(["evidence"] * 4)
    assert abridge("short quote", 40) == "short quote"


def test_long_quote_is_abridged_in_the_answer() -> None:
    long_quote = " ".join(["Revenue grew 21% across the region."] * 8)
    state = make_state(locked=[make_claim(long_quote)], gate_a={})

    answer, _ = assemble_answer(state)

    assert "…" in answer
    assert long_quote not in answer
    assert " (≈ paraphrase)" in answer  # no Gate A result means it cannot claim EXACT
