"""The funnel short-circuits per claim and only locks three-gate survivors (spec.md §11.5).

Fake NLI and fake critic, real Gates A and B logic: the fakes replace the model, never the
gate.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

import timing
from config import AppConfig, load_preset
from models import AtomicClaim, CriticVerdict, ParentChunk, VerificationOutcome
from verification import critic_agent, nli_gate
from verification.funnel import dropped_modalities, run_funnel
from verification.nli_gate import NliOutput

P1 = "p_000000000001"
QUESTION = "How did revenue and costs move?"
PARENT_TEXT = (
    "Revenue grew 21% in 2021 across every region. Costs fell in every region. "
    "Margin improved by 3 points."
)
QUOTE_REVENUE = "Revenue grew 21% in 2021 across every region."
QUOTE_COSTS = "Costs fell in every region."
QUOTE_MARGIN = "Margin improved by 3 points."


@pytest.fixture
def cfg() -> AppConfig:
    return load_preset("lite")


class FakeNli:
    tag = "fake-nli"
    max_length = 512

    def __init__(self, outputs: list[NliOutput]) -> None:
        self.outputs = list(outputs)
        self.batches: list[list[tuple[str, str]]] = []

    def count_tokens(self, text: str) -> int:
        return len(text)

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[NliOutput]:
        self.batches.append(list(pairs))
        head, self.outputs = self.outputs[: len(pairs)], self.outputs[len(pairs) :]
        return head


class FakeCritic:
    def __init__(self, raws: list[str]) -> None:
        self.raws = list(raws)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> CriticVerdict:
        self.calls.append(kwargs)
        raw = self.raws.pop(0)
        return kwargs["schema"].model_validate_json(raw)


def verdict_json(status: str, category: str) -> str:
    return json.dumps(
        {"status": status, "flaw_category": category, "critique": "Named defect."}
    )


PASS_NLI = NliOutput(0.95, 0.04, 0.01)
FAIL_NLI = NliOutput(0.05, 0.05, 0.90)


def make_parent() -> ParentChunk:
    return ParentChunk(
        parent_id=P1,
        doc_id="d_0123456789ab",
        title="Annual report",
        heading_path=["Results", "Revenue"],
        text=PARENT_TEXT,
        token_count=40,
        ordinal=0,
    )


def make_claim(claim_id: str, quote: str, point: str) -> AtomicClaim:
    return AtomicClaim.model_validate(
        {
            "claim_id": claim_id,
            "point": point,
            "evidence": [{"parent_id": P1, "exact_quote": quote}],
            "interpretation": (
                "The result was broad rather than local, "
                "because the figure moved across every region."
            ),
        }
    )


def install_fakes(
    monkeypatch: pytest.MonkeyPatch, nli: FakeNli, critic: FakeCritic
) -> None:
    monkeypatch.setattr(nli_gate, "get_nli", lambda _cfg: nli)
    monkeypatch.setattr(critic_agent, "structured_call", critic)


def test_every_gate_in_order_with_only_survivors_locked(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """c01 fails C, c02 fails A, c03 fails B, c04 is the only fully verified claim."""
    claims = [
        make_claim("c01", QUOTE_REVENUE, "Revenue grew 21% in 2021."),
        make_claim("c02", QUOTE_REVENUE, "Revenue grew 17% in 2021."),
        make_claim("c03", QUOTE_COSTS, "Costs fell in every region."),
        make_claim("c04", QUOTE_MARGIN, "Margin improved by 3 points."),
    ]
    nli = FakeNli([PASS_NLI, FAIL_NLI, PASS_NLI])
    critic = FakeCritic([verdict_json("FAIL", "CAUSAL_LEAP"), verdict_json("PASS", "NONE")])
    install_fakes(monkeypatch, nli, critic)

    outcome = run_funnel(claims, {P1: make_parent()}, QUESTION, cfg)

    assert [claim.claim_id for claim in outcome.locked] == ["c04"]
    assert [claim.claim_id for claim in outcome.failed] == ["c01", "c02", "c03"]
    assert outcome.claims_drafted == 4
    assert outcome.claims_passed_a == 3
    assert outcome.claims_passed_b == 2
    assert len(outcome.gate_a) == 4
    assert len(outcome.gate_b) == 3
    assert len(outcome.gate_c) == 2
    assert [packet.origin for packet in outcome.packets] == ["A", "B", "C"]
    assert [packet.claim_id for packet in outcome.packets] == ["c02", "c03", "c01"]

    # Gate B saw only A-passing claims, in claim order.
    assert len(nli.batches) == 1
    assert [pair[1] for pair in nli.batches[0]] == [
        "Revenue grew 21% in 2021.",
        "Costs fell in every region.",
        "Margin improved by 3 points.",
    ]
    # Gate C saw only B-passing claims.
    assert len(critic.calls) == 2
    assert "Margin improved by 3 points." in critic.calls[1]["user"]


def test_a_packet_preserves_the_evidence_gap(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    claims = [make_claim("c01", QUOTE_REVENUE, "Revenue grew 17% in 2021.")]
    install_fakes(monkeypatch, FakeNli([]), FakeCritic([]))

    outcome = run_funnel(claims, {P1: make_parent()}, QUESTION, cfg)

    (packet,) = outcome.packets
    assert packet.origin == "A"
    assert packet.code == "FACT_PARITY_MISMATCH"
    assert packet.evidence_missing is True
    assert "17%" in packet.detail
    assert outcome.locked == []
    assert outcome.gate_b == []
    assert outcome.gate_c == []


def test_b_failure_never_reaches_the_critic(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    claims = [make_claim("c01", QUOTE_COSTS, "Costs fell in every region.")]
    critic = FakeCritic([])
    install_fakes(monkeypatch, FakeNli([FAIL_NLI]), critic)

    outcome = run_funnel(claims, {P1: make_parent()}, QUESTION, cfg)

    assert [packet.origin for packet in outcome.packets] == ["B"]
    assert outcome.packets[0].code == "NLI_CONTRADICTED"
    assert outcome.packets[0].evidence_missing is False
    assert critic.calls == []
    assert outcome.locked == []


def test_b_packet_names_the_modality_dropped_from_the_point(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    shipping = (
        "Orders placed before 2 p.m. local time usually leave the warehouse the same day."
    )
    claim = make_claim(
        "c01",
        shipping,
        "Orders placed before 2 p.m. local time leave the warehouse the same day.",
    )
    parent = make_parent().model_copy(update={"text": shipping})
    critic = FakeCritic([])
    install_fakes(monkeypatch, FakeNli([NliOutput(0.72, 0.28, 0.001)]), critic)

    outcome = run_funnel([claim], {P1: parent}, QUESTION, cfg)

    (packet,) = outcome.packets
    assert packet.origin == "B"
    assert packet.code == "NLI_NOT_ENTAILED"
    assert 'quote modality dropped from point: "usually"' in packet.detail
    assert '"usually"' in packet.repair_hint
    assert critic.calls == []


def test_dropped_modalities_ignores_terms_kept_in_the_point() -> None:
    quote = "Orders usually leave the same day."
    assert dropped_modalities(quote, quote) == []
    assert dropped_modalities(quote, "Orders leave the same day.") == ["usually"]
    assert dropped_modalities(
        "Results may in some cases differ.", "Results differ."
    ) == ["may", "in some cases"]


class FakeClock:
    """Monotonic clock that advances 0.1 s on every reading."""

    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        self.t += 0.1
        return self.t


def test_gate_b_ms_excludes_the_cold_nli_reload(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The preload before Gate B is outside its timed window."""
    monkeypatch.setattr(timing, "perf_counter", FakeClock())
    nli = FakeNli([PASS_NLI])
    critic = FakeCritic([verdict_json("PASS", "NONE")])
    loads: list[int] = []

    def load(_cfg: AppConfig) -> FakeNli:
        loads.append(len(loads))
        if len(loads) == 1:
            # Simulate a cold load: five clock reads, 500 ms, before scoring starts.
            for _ in range(5):
                timing.perf_counter()
        return nli

    monkeypatch.setattr(nli_gate, "get_nli", load)
    monkeypatch.setattr(critic_agent, "structured_call", critic)
    claim = make_claim("c01", QUOTE_MARGIN, "Margin improved by 3 points.")

    outcome = run_funnel([claim], {P1: make_parent()}, QUESTION, cfg)

    assert len(loads) == 2  # one preload, one cached hit inside score_claims
    assert outcome.gate_a_ms == 100.0
    assert outcome.gate_b_ms == 100.0
    assert outcome.gate_c_ms == 100.0


def test_empty_draft_touches_no_model(cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    def never(_cfg: AppConfig) -> FakeNli:
        raise AssertionError("NLI must not load for an empty draft")

    monkeypatch.setattr(nli_gate, "get_nli", never)
    monkeypatch.setattr(critic_agent, "structured_call", FakeCritic([]))

    outcome = run_funnel([], {P1: make_parent()}, QUESTION, cfg)

    assert outcome.locked == []
    assert outcome.packets == []
    assert outcome.claims_drafted == 0
    assert outcome.claims_passed_a == 0
    assert outcome.claims_passed_b == 0


def test_missing_parent_fails_loudly(cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    install_fakes(monkeypatch, FakeNli([]), FakeCritic([]))

    with pytest.raises(ValueError, match="parent chunk"):
        run_funnel(
            [make_claim("c01", QUOTE_REVENUE, "Revenue grew 21% in 2021.")],
            {},
            QUESTION,
            cfg,
        )


def test_outcome_round_trips_through_json(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The outcome is a contract: it must survive a checkpoint unchanged."""
    claims = [make_claim("c01", QUOTE_MARGIN, "Margin improved by 3 points.")]
    install_fakes(monkeypatch, FakeNli([PASS_NLI]), FakeCritic([verdict_json("PASS", "NONE")]))

    outcome = run_funnel(claims, {P1: make_parent()}, QUESTION, cfg)

    assert VerificationOutcome.model_validate_json(outcome.model_dump_json()) == outcome
