"""Gate A is a proof, not a heuristic (spec.md §11.2, cases A1-A4).

No models, no network, no filesystem. The latency test is part of the contract: Gate A is
the only gate whose budget is stated in milliseconds.
"""

from __future__ import annotations

import time

import pytest

from config import AppConfig, load_preset
from models import AtomicClaim, Evidence, GateACode, GateAResult, ParentChunk
from verification.atoms import extract_number_atoms
from verification.deterministic import gate_a

P1 = "p_000000000001"
P2 = "p_000000000002"
QUOTE = "Revenue grew 21% in 2021 across every region."
PARENT_TEXT = (
    "Revenue grew 21% in 2021 across every region. Costs fell by 3 percent in the "
    "same period. Margin improved by 3 points."
)
POINT = "Revenue grew 21% in 2021."
INTERPRETATION = "Revenue rose across the region last year."


@pytest.fixture
def cfg() -> AppConfig:
    return load_preset("lite")


def make_parent(text: str = PARENT_TEXT, parent_id: str = P1) -> ParentChunk:
    return ParentChunk(
        parent_id=parent_id,
        doc_id="d_0123456789ab",
        title="Annual report",
        heading_path=["Results"],
        text=text,
        token_count=60,
        ordinal=0,
    )


def make_claim(
    quote: str = QUOTE,
    *,
    parent_id: str = P1,
    point: str = POINT,
    interpretation: str = INTERPRETATION,
) -> AtomicClaim:
    return AtomicClaim.model_validate(
        {
            "claim_id": "c01",
            "point": point,
            "evidence": [{"parent_id": parent_id, "exact_quote": quote}],
            "interpretation": interpretation,
        }
    )


def raw_claim(quote: str, *, parent_id: str = P1) -> AtomicClaim:
    """Bypass the schema for A1: the contract's bounds normally prevent these quotes."""
    return AtomicClaim.model_construct(
        claim_id="c01",
        point=POINT,
        evidence=[
            Evidence.model_construct(parent_id=parent_id, exact_quote=quote)
        ],
        interpretation=INTERPRETATION,
    )


def codes(result: GateAResult) -> list[str]:
    return [failure.code.value for failure in result.failures]


# ------------------------------------------------------------------------------ A1


def test_a1_short_quote_fails_with_an_evidence_gap(cfg: AppConfig) -> None:
    result = gate_a(raw_claim("Too short."), make_parent(), cfg)

    assert result.passed is False
    assert GateACode.QUOTE_TOO_SHORT.value in codes(result)
    assert result.evidence_missing is True


def test_a1_long_quote_fails_without_an_evidence_gap(cfg: AppConfig) -> None:
    """A too-wide quote is a narrowing problem, not a retrieval problem."""
    result = gate_a(raw_claim(PARENT_TEXT * 6), make_parent(), cfg)

    assert result.passed is False
    assert codes(result) == [GateACode.QUOTE_TOO_LONG.value]
    assert result.evidence_missing is False


# ------------------------------------------------------------------------------ A2


def test_a2_exact_quote_passes(cfg: AppConfig) -> None:
    result = gate_a(make_claim(), make_parent(), cfg)

    assert (result.passed, result.quote_match, result.partial_ratio) == (True, "EXACT", 100.0)
    assert result.failures == []


def test_a2_one_character_drift_is_accepted_but_flagged(cfg: AppConfig) -> None:
    long_quote = QUOTE + " Costs fell by 3 percent in the same period."
    drifted = long_quote.replace("every", "evry")

    result = gate_a(make_claim(drifted), make_parent(), cfg)

    assert result.passed is True
    assert result.quote_match == "FUZZY"
    assert 98.0 <= result.partial_ratio < 100.0


def test_a2_unrelated_quote_fails_closed(cfg: AppConfig) -> None:
    result = gate_a(
        make_claim("The moon is made of green cheese and tastes lovely."),
        make_parent(),
        cfg,
    )

    assert result.passed is False
    assert GateACode.QUOTE_NOT_FOUND.value in codes(result)
    assert (result.quote_match, result.evidence_missing) == ("NONE", True)


# ------------------------------------------------------------------------------ A3


def test_a3_citing_another_parent_fails(cfg: AppConfig) -> None:
    result = gate_a(make_claim(parent_id=P2), make_parent(parent_id=P1), cfg)

    assert result.passed is False
    assert GateACode.EVIDENCE_PARENT_MISMATCH.value in codes(result)
    assert result.evidence_missing is True


# ------------------------------------------------------------------------------ A4


def test_a4_wrong_percentage_reports_the_missing_atom(cfg: AppConfig) -> None:
    result = gate_a(
        make_claim(
            point="Revenue grew 12% in 2021.",
            interpretation="Revenue grew 12 percent overall.",
        ),
        make_parent(),
        cfg,
    )

    assert result.passed is False
    (failure,) = result.failures
    assert failure.code == GateACode.FACT_PARITY_MISMATCH
    assert "12%" in failure.missing_atoms
    assert result.evidence_missing is True


def test_a4_invented_entity_is_not_an_evidence_gap(cfg: AppConfig) -> None:
    result = gate_a(
        make_claim(
            point="Revenue grew 21% in 2021 in Berlin.",
            interpretation="Berlin saw the growth.",
        ),
        make_parent(),
        cfg,
    )

    assert result.passed is False
    (failure,) = result.failures
    assert failure.code == GateACode.FACT_PARITY_MISMATCH
    assert "Berlin" in failure.missing_atoms
    assert result.evidence_missing is False


ENTITY_INTERP = "The claim is checked against the parent text."


def test_a4_possessive_entity_matches_base_and_spaced_parent(cfg: AppConfig) -> None:
    parent = make_parent(PARENT_TEXT + " The Omura 's whale was found on a beach.")

    result = gate_a(
        make_claim(
            point="Omura's whale was found on a beach.",
            interpretation=ENTITY_INTERP,
        ),
        parent,
        cfg,
    )

    assert result.passed is True


def test_a4_missing_possessive_entity_still_fails(cfg: AppConfig) -> None:
    result = gate_a(
        make_claim(
            point="Dracone's car spun on the track.",
            interpretation=ENTITY_INTERP,
        ),
        make_parent(),
        cfg,
    )

    assert result.passed is False
    (failure,) = result.failures
    assert failure.code == GateACode.FACT_PARITY_MISMATCH
    assert "Dracone's" in failure.missing_atoms


def test_a4_diacritics_are_folded_for_entity_matching(cfg: AppConfig) -> None:
    parent = make_parent(PARENT_TEXT + " Franc\u0327ois E\u0301tienne was a ruler.")

    result = gate_a(
        make_claim(
            point="François Etienne was a ruler.",
            interpretation=ENTITY_INTERP,
        ),
        parent,
        cfg,
    )

    assert result.passed is True


def test_a4_clitics_and_common_sentence_words_are_not_entities(cfg: AppConfig) -> None:
    parent = make_parent(PARENT_TEXT + " The plan was delayed.")

    result = gate_a(
        make_claim(
            point="It's noted that initially the plan was delayed.",
            interpretation=ENTITY_INTERP,
        ),
        parent,
        cfg,
    )

    assert result.passed is True


def test_a4_entity_token_needs_a_word_boundary(cfg: AppConfig) -> None:
    parent = make_parent(PARENT_TEXT + " The road has exits 16E and 17 near Secaucus.")

    result = gate_a(
        make_claim(
            point="The road has exits 16E and 17 near Secaucus.",
            interpretation=ENTITY_INTERP,
        ),
        parent,
        cfg,
    )

    assert result.passed is True


def test_a4_hyphenated_span_can_match_its_parts(cfg: AppConfig) -> None:
    parent = make_parent(PARENT_TEXT + " Russia and Turkey relations worsened after it.")

    result = gate_a(
        make_claim(
            point="Russia-Turkey relations worsened after it.",
            interpretation=ENTITY_INTERP,
        ),
        parent,
        cfg,
    )

    assert result.passed is True


def test_a4_spelled_out_number_in_parent_matches_digit(cfg: AppConfig) -> None:
    parent = make_parent(PARENT_TEXT + " The series ran for two seasons on CBS.")

    result = gate_a(
        make_claim(
            point="The series ran for 2 seasons on CBS.",
            interpretation=ENTITY_INTERP,
        ),
        parent,
        cfg,
    )

    assert result.passed is True


def test_a4_wrong_spelled_out_number_still_fails(cfg: AppConfig) -> None:
    parent = make_parent(PARENT_TEXT + " The series ran for three seasons on CBS.")

    result = gate_a(
        make_claim(
            point="The series ran for 2 seasons on CBS.",
            interpretation=ENTITY_INTERP,
        ),
        parent,
        cfg,
    )

    assert result.passed is False
    (failure,) = result.failures
    assert "2" in failure.missing_atoms


@pytest.mark.parametrize(
    ("claim_year", "parent_years"),
    [("2007-2011", "2007 -- 11"), ("2007-2008", "2007 -- 08")],
)
def test_a4_abbreviated_year_range_expands(
    cfg: AppConfig, claim_year: str, parent_years: str
) -> None:
    parent = make_parent(PARENT_TEXT + f" He played from {parent_years} for the band.")

    result = gate_a(
        make_claim(
            point=f"He played from {claim_year} for the band.",
            interpretation=ENTITY_INTERP,
        ),
        parent,
        cfg,
    )

    assert result.passed is True


def test_a4_formats_are_canonicalised_before_comparison() -> None:
    def keys(text: str) -> set[tuple[object, str]]:
        return {atom.key for atom in extract_number_atoms(text)}

    assert keys("1,500") == keys("1500")
    assert keys("12 percent") == keys("12%")
    assert keys("0.12") != keys("12%")
    assert keys("1.5 billion") != keys("1.5")
    year = extract_number_atoms("2021")[0]
    assert year.label == "2021"
    assert year.is_year is True
    assert year.key[1] == "SCALAR"  # the tag never changes the comparison key


# ------------------------------------------------------------------------------ A5


def test_negation_hit_flags_but_does_not_fail(cfg: AppConfig) -> None:
    text = "All patients improved except those over 65 in the trial cohort."
    result = gate_a(
        make_claim(
            text,
            point="All patients improved.",
            interpretation="Patients improved in the trial.",
        ),
        make_parent(text),
        cfg,
    )

    assert result.passed is True
    assert result.negation_flag is True
    assert result.negation_hits == ["except"]


def test_negation_outside_the_window_is_ignored(cfg: AppConfig) -> None:
    text = QUOTE + " " + "neutral padding filler text " * 14 + "however the trend reversed."

    result = gate_a(make_claim(QUOTE), make_parent(text), cfg)

    assert result.negation_flag is False
    assert result.negation_hits == []


# --------------------------------------------------------------------------- budget


FUZZY_QUOTE = (
    QUOTE + " Costs fell by 3 percent in the same period."
).replace("every", "evry")


@pytest.mark.parametrize(
    ("quote", "expected_match"),
    [(QUOTE, "EXACT"), (FUZZY_QUOTE, "FUZZY")],
    ids=["exact", "paraphrased"],
)
def test_gate_a_stays_under_five_milliseconds_per_claim(
    cfg: AppConfig, quote: str, expected_match: str
) -> None:
    """The fuzzy path is the expensive one: it scores the quote against 6 KB of parent."""
    parent = make_parent((PARENT_TEXT + " ") * 50)  # ~6 KB
    claim = make_claim(quote)
    warm = gate_a(claim, parent, cfg)  # warm the caches
    assert warm.quote_match == expected_match, "the timed path is not the intended one"

    # CPU time, best of three batches: Gate A is pure Python with no waiting, and the
    # fastest batch is not affected by other processes preempting the test under load.
    runs = 20
    batches: list[float] = []
    for _ in range(3):
        started = time.process_time()
        for _ in range(runs):
            gate_a(claim, parent, cfg)
        batches.append((time.process_time() - started) * 1000 / runs)
    per_claim_ms = min(batches)

    assert per_claim_ms < 5.0, (
        f"{expected_match} Gate A took {per_claim_ms:.2f} ms per claim on a 6 KB parent"
    )


# ------------------------------------------------------------------------ evidence gap


def test_absent_quote_keeps_the_gap_when_the_point_also_invents_a_name(
    cfg: AppConfig,
) -> None:
    """A4 must OR into `evidence_missing`, not assign over A2's verdict (spec.md §11.2).

    The claim has two defects: the quote is absent from this parent and the point names
    an entity the parent never mentions. The quote may still exist in another parent, so
    the router must see an evidence gap and spend its one repair retrieval.
    """
    claim = make_claim(
        "Profits collapsed across every division.",
        point="Profits collapsed 40% in Berlin.",
        interpretation="Profits fell sharply in Berlin.",
    )

    result = gate_a(claim, make_parent(), cfg)

    assert codes(result) == ["QUOTE_NOT_FOUND", "FACT_PARITY_MISMATCH"]
    assert result.evidence_missing is True
