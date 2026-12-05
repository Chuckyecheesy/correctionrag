"""draft_pei through RAGState, with a fake transport (D1, D5, G8; spec.md §10, §12.1).

These are graph-level tests in the sense that matters: they call the node with a real
``RAGState``, run the real prompt rendering and real ``parse_draft``, and assert on the
partial state the node would hand the next edge. Only ``structured_call`` is faked, so no
Ollama and no weights are involved.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from config import AppConfig, load_preset
from graph import nodes
from graph.claims import claim_fingerprint, dedupe_by_fingerprint
from graph.nodes import draft_pei
from models import AtomicClaim, FailurePacket, ParentChunk, SchemaCode
from state import RAGState

P1, P2, P3, P4 = (f"p_{i:012x}" for i in range(1, 5))
QUOTE = "Revenue grew 21% in 2021 across every region."
PARENT_TEXT = (
    "Revenue grew 21% in 2021 across every region. Costs fell in every region. "
    "Margin improved by 3 points. Headcount was unchanged."
)
POINT = "Revenue grew 21% in 2021."
INTERPRETATION = "Revenue rose across the region last year."


@pytest.fixture
def cfg() -> AppConfig:
    return load_preset("lite")


class FakeDrafter:
    """Stands in for ``structured_call``; records the rendered call it received."""

    def __init__(self, raw: str) -> None:
        self.raw = raw
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return self.raw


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


def draft_json(*claims: Any, aspects: list[str] | None = None) -> str:
    return json.dumps({"claims": list(claims), "unanswerable_aspects": aspects or []})


def make_parent(parent_id: str) -> ParentChunk:
    return ParentChunk(
        parent_id=parent_id,
        doc_id="d_0123456789ab",
        title="Annual report",
        heading_path=["Results", "Revenue"],
        text=PARENT_TEXT,
        token_count=60,
        ordinal=0,
    )


def make_state(
    *parent_ids: str,
    locked: tuple[AtomicClaim, ...] = (),
    draft_attempts: int = 0,
    packets: tuple[FailurePacket, ...] = (),
) -> RAGState:
    return RAGState(
        query="What was revenue growth in 2021?",
        band="HIGH",
        selected_parent_ids=list(parent_ids),
        parents_by_id={pid: make_parent(pid) for pid in parent_ids},
        locked_claims=list(locked),
        draft_attempts=draft_attempts,
        failure_packets=list(packets),
    )


def test_d1_truncates_one_point_and_keeps_all_four_claims(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    point = "A" * 300 + "." + "B" * 159
    fake = FakeDrafter(
        draft_json(
            make_claim("c01", P1, point=point),
            make_claim("c02", P2),
            make_claim("c03", P3),
            make_claim("c04", P4),
        )
    )
    monkeypatch.setattr(nodes, "structured_call", fake)
    state = make_state(P1, P2, P3, P4)

    update = draft_pei(state, cfg)

    draft = update["draft"]
    assert draft is not None
    assert [claim.claim_id for claim in draft.claims] == ["c01", "c02", "c03", "c04"]
    assert draft.claims[0].point == "A" * 300 + "."
    assert len(update["truncations"]["c01"]) == 1
    assert update["truncations"]["c01"][0].kept_chars == 301
    assert update["failure_packets"] == []
    assert update["draft_attempts"] == 1
    assert "retry_count" not in update  # truncation is not a retry trigger
    assert len(fake.calls) == 1
    assert fake.calls[0]["validate"] is None
    assert "DO NOT RE-EMIT" not in fake.calls[0]["user"]
    assert 'parent_id="p_000000000001"' in fake.calls[0]["user"]


def test_d5_one_malformed_claim_does_not_discard_the_draft(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeDrafter(
        draft_json(
            make_claim("c01", P1),
            make_claim("c02", P2, with_evidence=False),
            make_claim("c03", P3),
        )
    )
    monkeypatch.setattr(nodes, "structured_call", fake)

    update = draft_pei(make_state(P1, P2, P3), cfg)

    draft = update["draft"]
    assert draft is not None
    assert [claim.claim_id for claim in draft.claims] == ["c01", "c03"]
    (packet,) = update["failure_packets"]
    assert (packet.claim_id, packet.code) == (
        "c02",
        SchemaCode.CLAIM_SCHEMA_INVALID.value,
    )
    assert packet.repairable is True
    assert update["draft_attempts"] == 1
    assert len(fake.calls) == 1  # the node never re-asks the model itself


def test_g8_locked_claim_re_emitted_with_a_new_id_is_dropped_silently(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    locked = AtomicClaim.model_validate(make_claim("c09", P1))
    rederived = make_claim("c02", P1)  # same parent and point, new claim_id
    fresh = make_claim("c01", P2, point="Costs fell in every region.")
    fake = FakeDrafter(draft_json(rederived, fresh))
    monkeypatch.setattr(nodes, "structured_call", fake)
    prior_packet = FailurePacket(
        claim_id="c09",
        origin="A",
        code="QUOTE_NOT_FOUND",
        detail="quote not found in parent",
        repairable=True,
        repair_hint="copy a contiguous span",
    )
    state = make_state(P1, P2, locked=(locked,), draft_attempts=1, packets=(prior_packet,))
    before = [claim.model_dump() for claim in state.locked_claims]

    update = draft_pei(state, cfg)

    draft = update["draft"]
    assert draft is not None
    assert [claim.claim_id for claim in draft.claims] == ["c01"]
    assert update["failure_packets"] == []  # a duplicate is not a repairable defect
    assert update["trace"][0].detail["locked_duplicates"] == 1
    # The locked claim is untouched: same objects, same bytes.
    assert [claim.model_dump() for claim in state.locked_claims] == before
    assert state.locked_claims[0] is locked

    user = fake.calls[0]["user"]
    assert "DO NOT RE-EMIT" in user
    assert "attempt 2 of 3" in user
    assert POINT in user


def test_fingerprint_ignores_case_and_whitespace() -> None:
    claim = AtomicClaim.model_validate(make_claim("c01", P1))
    variant = AtomicClaim.model_validate(
        make_claim("c07", P1, point="  revenue   grew 21% in 2021.  ")
    )

    assert claim_fingerprint(variant) == claim_fingerprint(claim)


def test_dedupe_by_fingerprint_keeps_the_earliest_instance() -> None:
    first = AtomicClaim.model_validate(make_claim("c01", P1))
    second = AtomicClaim.model_validate(make_claim("c02", P1))
    third = AtomicClaim.model_validate(make_claim("c03", P2))

    kept = dedupe_by_fingerprint([first, second, third])

    assert kept == [first, third]
    assert kept[0] is first


def test_envelope_failure_becomes_one_repairable_packet(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeDrafter("not json at all")
    monkeypatch.setattr(nodes, "structured_call", fake)
    state = make_state(P1)

    update = draft_pei(state, cfg)

    assert update["draft"] is None
    (packet,) = update["failure_packets"]
    assert packet.code == SchemaCode.ENVELOPE_UNPARSEABLE.value
    assert (packet.origin, packet.repairable) == ("SCHEMA", True)
    assert update["draft_attempts"] == 1
    assert update["telemetry"].llm_calls == 1
