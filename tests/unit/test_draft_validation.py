"""Draft parsing is per-claim, never all-or-nothing (spec.md §10.2, cases D1-D9).

These tests are pure: no model, no network, no Qdrant. They assert the packet codes and
the truncation records, because those are what the retry router and the trace observe.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from config import AppConfig, load_preset
from errors import SchemaViolation
from graph.draft_validation import parse_draft
from models import DraftParseResult, SchemaCode

P1, P2, P3, P4, P5, P6, P7 = (f"p_{i:012x}" for i in range(1, 8))
SELECTED = {P1, P2, P3, P4, P5, P6, P7}

QUOTE = "Revenue grew 21% in 2021 across every region."
POINT = "Revenue grew 21% in 2021."
INTERPRETATION = "Revenue rose across the region last year."


@pytest.fixture
def cfg() -> AppConfig:
    return load_preset("lite")


def make_claim(
    claim_id: str = "c01",
    parent: str = P1,
    *,
    point: str = POINT,
    interpretation: str = INTERPRETATION,
    with_evidence: bool = True,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "claim_id": claim_id,
        "point": point,
        "interpretation": interpretation,
    }
    if with_evidence:
        body["evidence"] = [{"parent_id": parent, "exact_quote": QUOTE}]
    return body


def envelope(*claims: Any, aspects: list[str] | None = None, **extra: Any) -> str:
    return json.dumps(
        {
            "claims": list(claims),
            "unanswerable_aspects": aspects or [],
            **extra,
        }
    )


def codes(result: DraftParseResult) -> list[str]:
    return [packet.code for packet in result.packets]


def test_d1_overlength_point_is_truncated_and_siblings_survive(cfg: AppConfig) -> None:
    """460 chars with a boundary at 300: repair it, keep all four claims, no retry."""
    point = "A" * 300 + "." + "B" * 159
    assert len(point) == 460

    result = parse_draft(
        envelope(
            make_claim("c01", P1, point=point),
            make_claim("c02", P2),
            make_claim("c03", P3),
            make_claim("c04", P4),
        ),
        SELECTED,
        cfg,
    )

    assert result.accepted_claim_count == 4
    assert result.packets == []
    assert len(result.truncations) == 1
    truncation = result.truncations[0]
    assert (truncation.claim_id, truncation.field) == ("c01", "point")
    assert (truncation.original_chars, truncation.kept_chars) == (460, 301)
    assert result.draft is not None
    assert result.draft.claims[0].point == "A" * 300 + "."


def test_d2_a_dropped_qualifier_refuses_instead_of_truncating(cfg: AppConfig) -> None:
    point = "A" * 390 + "." + " except patients over 65"

    result = parse_draft(envelope(make_claim("c01", P1, point=point)), SELECTED, cfg)

    assert result.accepted_claim_count == 0
    assert result.truncations == []
    (packet,) = result.packets
    assert packet.code == SchemaCode.FIELD_OVERLENGTH_QUALIFIER.value
    assert packet.repairable is True
    assert "except" in packet.detail


def test_d3_no_sentence_boundary_is_a_fragment(cfg: AppConfig) -> None:
    result = parse_draft(
        envelope(make_claim("c01", P1, point="A" * 430)), SELECTED, cfg
    )

    assert result.accepted_claim_count == 0
    (packet,) = result.packets
    assert packet.code == SchemaCode.FIELD_OVERLENGTH_FRAGMENT.value
    assert packet.repairable is True


def test_d4_far_over_the_cap_never_attempts_truncation(cfg: AppConfig) -> None:
    result = parse_draft(
        envelope(make_claim("c01", P1, point="A." * 450)), SELECTED, cfg
    )

    assert result.accepted_claim_count == 0
    assert result.truncations == []
    (packet,) = result.packets
    assert packet.code == SchemaCode.FIELD_OVERLENGTH.value
    assert packet.repairable is True


def test_d5_malformed_claim_does_not_discard_its_siblings(cfg: AppConfig) -> None:
    result = parse_draft(
        envelope(
            make_claim("c01", P1),
            make_claim("c02", P2, with_evidence=False),
            make_claim("c03", P3),
        ),
        SELECTED,
        cfg,
    )

    assert result.raw_claim_count == 3
    assert result.accepted_claim_count == 2
    assert result.dropped_claim_count == 1
    (packet,) = result.packets
    assert (packet.claim_id, packet.code) == ("c02", SchemaCode.CLAIM_SCHEMA_INVALID.value)
    assert packet.repairable is True


def test_d6_every_claim_malformed_still_returns_a_draft(cfg: AppConfig) -> None:
    result = parse_draft(
        envelope(
            make_claim("c01", P1, with_evidence=False),
            make_claim("c02", P2, with_evidence=False),
            make_claim("c03", P3, with_evidence=False),
        ),
        SELECTED,
        cfg,
    )

    assert result.envelope_ok is True
    assert result.draft is not None
    assert result.draft.claims == []
    assert result.accepted_claim_count == 0
    assert codes(result) == [SchemaCode.CLAIM_SCHEMA_INVALID.value] * 3
    assert all(packet.repairable for packet in result.packets)


def test_d7_unselected_parent_is_dropped_before_any_gate(cfg: AppConfig) -> None:
    result = parse_draft(
        envelope(make_claim("c01", "p_0000000000ff")), SELECTED, cfg
    )

    assert result.accepted_claim_count == 0
    (packet,) = result.packets
    assert packet.code == SchemaCode.PARENT_NOT_SELECTED.value
    assert packet.repairable is True


def test_d8_empty_draft_without_aspects_is_repairable(cfg: AppConfig) -> None:
    result = parse_draft(envelope(), SELECTED, cfg)

    assert result.envelope_ok is True
    assert result.draft is not None
    assert result.accepted_claim_count == 0
    (packet,) = result.packets
    assert packet.code == SchemaCode.EMPTY_DRAFT.value
    assert packet.repairable is True


def test_d9_empty_draft_with_aspects_is_an_honest_refusal(cfg: AppConfig) -> None:
    result = parse_draft(
        envelope(aspects=["market share", "2024 outlook"]), SELECTED, cfg
    )

    assert result.envelope_ok is True
    assert result.packets == []
    assert result.accepted_claim_count == 0
    assert result.draft is not None
    assert result.draft.unanswerable_aspects == ["market share", "2024 outlook"]


# ------------------------------------------------------------------- stage-order edges


def test_envelope_failure_raises_schema_violation(cfg: AppConfig) -> None:
    for raw in ("not json", '{"claims": 3}', "[]"):
        with pytest.raises(SchemaViolation):
            parse_draft(raw, SELECTED, cfg)


def test_unknown_top_level_keys_are_ignored(cfg: AppConfig) -> None:
    result = parse_draft(
        envelope(make_claim(), confidence=0.9, notes="extra"), SELECTED, cfg
    )

    assert result.accepted_claim_count == 1


def test_duplicate_claim_id_keeps_the_first(cfg: AppConfig) -> None:
    result = parse_draft(
        envelope(make_claim("c01", P1), make_claim("c01", P2)), SELECTED, cfg
    )

    assert result.accepted_claim_count == 1
    assert result.draft is not None
    assert result.draft.claims[0].parent_id == P1
    (packet,) = result.packets
    assert packet.code == SchemaCode.DUPLICATE_CLAIM_ID.value
    assert packet.repairable is True


def test_one_claim_per_parent_keeps_the_lowest_claim_id(cfg: AppConfig) -> None:
    result = parse_draft(
        envelope(make_claim("c02", P1), make_claim("c01", P1)), SELECTED, cfg
    )

    assert result.accepted_claim_count == 1
    assert result.draft is not None
    assert result.draft.claims[0].claim_id == "c01"
    (packet,) = result.packets
    assert (packet.claim_id, packet.code) == (
        "c02",
        SchemaCode.CLAIM_LIMIT_EXCEEDED.value,
    )
    assert packet.repairable is False


def test_draft_cap_keeps_the_first_four_usable_claims(cfg: AppConfig) -> None:
    claims = [make_claim(f"c0{i}", parent) for i, parent in enumerate(SELECTED, start=1)]

    result = parse_draft(envelope(*claims), SELECTED, cfg)

    assert result.raw_claim_count == len(SELECTED)
    assert result.accepted_claim_count == 4
    assert result.draft is not None
    assert [c.claim_id for c in result.draft.claims] == ["c01", "c02", "c03", "c04"]
    assert codes(result) == [SchemaCode.CLAIM_LIMIT_EXCEEDED.value] * (
        len(SELECTED) - 4
    )
    assert all(packet.repairable is False for packet in result.packets)


def test_interpretation_is_truncated_by_the_same_policy(cfg: AppConfig) -> None:
    interpretation = "B" * 300 + "." + "C" * 30

    result = parse_draft(
        envelope(make_claim("c01", P1, interpretation=interpretation)), SELECTED, cfg
    )

    assert result.accepted_claim_count == 1
    (truncation,) = result.truncations
    assert (truncation.field, truncation.kept_chars) == ("interpretation", 301)


def test_qualifier_match_is_whole_word_only(cfg: AppConfig) -> None:
    """"notable" must not read as the qualifier "not"."""
    point = "A" * 390 + "." + " notable results continue"

    result = parse_draft(envelope(make_claim("c01", P1, point=point)), SELECTED, cfg)

    assert result.accepted_claim_count == 1
    assert result.packets == []


def test_aspects_are_bounded_by_the_contract(cfg: AppConfig) -> None:
    result = parse_draft(
        envelope(aspects=[f"aspect {i}" for i in range(9)]), SELECTED, cfg
    )

    assert result.draft is not None
    assert len(result.draft.unanswerable_aspects) == 6
