"""Gate C audits with a fake critic; no Ollama, no weights (spec.md §11.4, §19.1).

The fake validates the same way ``structured_call`` does — ``schema.model_validate_json``
on the raw text — so C5 exercises the real ``ValidationError`` path rather than a
hand-raised stand-in.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from config import AppConfig, load_preset
from errors import CriticUnavailable
from models import AtomicClaim, CriticVerdict, FlawCategory, GateAResult, ParentChunk
from verification import critic_agent
from verification.critic_agent import audit

P1 = "p_000000000001"
QUOTE = "Revenue grew 21% in 2021 across every region."
POINT = "Revenue grew 21% in 2021."
INTERPRETATION = "Revenue rose across the region last year."
PARENT_TEXT = (
    "Revenue grew 21% in 2021 across every region. However, costs rose faster than "
    "revenue in the same period, so margin fell by 2 points."
)
QUESTION = "What happened to revenue?"


@pytest.fixture
def cfg() -> AppConfig:
    return load_preset("lite")


class FakeCritic:
    """Validates like the real transport; records the call it received."""

    def __init__(self, raw: str) -> None:
        self.raw = raw
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> CriticVerdict:
        self.calls.append(kwargs)
        return kwargs["schema"].model_validate_json(self.raw)


def verdict_json(
    status: str, category: str, critique: str = "The chunk conditions this statement."
) -> str:
    return json.dumps({"status": status, "flaw_category": category, "critique": critique})


def make_claim(claim_id: str = "c01") -> AtomicClaim:
    return AtomicClaim.model_validate(
        {
            "claim_id": claim_id,
            "point": POINT,
            "evidence": [{"parent_id": P1, "exact_quote": QUOTE}],
            "interpretation": INTERPRETATION,
        }
    )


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


def make_gate_a(*, flag: bool = True, hits: list[str] | None = None) -> GateAResult:
    return GateAResult(
        claim_id="c01",
        passed=True,
        quote_match="EXACT",
        partial_ratio=100.0,
        negation_flag=flag,
        negation_hits=hits or ["however"],
    )


def run_audit(
    monkeypatch: pytest.MonkeyPatch,
    cfg: AppConfig,
    raw: str,
    *,
    claims: list[AtomicClaim] | None = None,
    parents: dict[str, ParentChunk] | None = None,
    gate_a: dict[str, GateAResult] | None = None,
) -> tuple[FakeCritic, dict[str, CriticVerdict], list[Any]]:
    fake = FakeCritic(raw)
    monkeypatch.setattr(critic_agent, "structured_call", fake)
    batch = claims if claims is not None else [make_claim()]
    verdicts, packets = audit(
        batch,
        QUESTION,
        parents if parents is not None else {P1: make_parent()},
        gate_a if gate_a is not None else {"c01": make_gate_a()},
        cfg,
    )
    return fake, verdicts, packets


# ------------------------------------------------------------------------ C1-C4


@pytest.mark.parametrize(
    "category",
    [
        "CAUSAL_LEAP",  # C1
        "SCOPE_OVERREACH",  # C2
        "NEGATION_FLIP",  # C3
        "CONTEXT_OMISSION",  # C4
    ],
)
def test_c1_c4_flaw_becomes_a_c_packet(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, category: str
) -> None:
    _, verdicts, packets = run_audit(
        monkeypatch, cfg, verdict_json("FAIL", category, "It drops the 'However' clause.")
    )

    verdict = verdicts["c01"]
    assert verdict.status == "FAIL"
    assert verdict.flaw_category is FlawCategory(category)
    (packet,) = packets
    assert packet.claim_id == "c01"
    assert packet.origin == "C"
    assert packet.code == category
    assert packet.detail == "It drops the 'However' clause."
    assert packet.evidence_missing is False
    assert packet.repairable is True


def test_pass_locks_without_a_packet(cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    _, verdicts, packets = run_audit(monkeypatch, cfg, verdict_json("PASS", "NONE"))

    assert verdicts["c01"].status == "PASS"
    assert packets == []


# ----------------------------------------------------------------------------- C5


def test_c5_pass_with_a_flaw_fails_closed_as_critic_error(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The schema rejects the verdict; the gate must not fall back to the model's PASS."""
    _, verdicts, packets = run_audit(
        monkeypatch, cfg, verdict_json("PASS", "CAUSAL_LEAP", "It implies causation.")
    )

    verdict = verdicts["c01"]
    assert verdict.status == "FAIL"
    assert verdict.flaw_category is FlawCategory.CRITIC_ERROR
    (packet,) = packets
    assert packet.origin == "C"
    assert packet.code == "CRITIC_ERROR"
    assert packet.evidence_missing is False
    assert "PASS requires flaw_category=NONE" in packet.detail


def test_c5_fail_with_none_is_also_a_critic_error(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, verdicts, packets = run_audit(monkeypatch, cfg, verdict_json("FAIL", "NONE"))

    assert verdicts["c01"].flaw_category is FlawCategory.CRITIC_ERROR
    assert [packet.code for packet in packets] == ["CRITIC_ERROR"]


# ----------------------------------------------------------------- transport/prompt


def test_dead_critic_aborts_instead_of_failing_one_claim(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No critic means no claim can be verified: the request fails closed, no packet."""

    def dead(**_kwargs: Any) -> CriticVerdict:
        raise CriticUnavailable("critic connection refused")

    monkeypatch.setattr(critic_agent, "structured_call", dead)

    with pytest.raises(CriticUnavailable):
        audit(
            [make_claim(), make_claim("c02")],
            QUESTION,
            {P1: make_parent()},
            {"c01": make_gate_a(), "c02": make_gate_a()},
            cfg,
        )


def test_prompt_fences_the_full_parent_and_reports_the_negation_flag(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, _, _ = run_audit(monkeypatch, cfg, verdict_json("PASS", "NONE"))

    (call,) = fake.calls
    assert call["role"] == "critic"
    assert call["schema"] is CriticVerdict
    assert f'<<<EVIDENCE parent_id="{P1}"' in call["user"]
    assert f'<<<END parent_id="{P1}">>>' in call["user"]
    # The whole chunk, including the clause the quote leaves out.
    assert "However, costs rose faster" in call["user"]
    assert "DETERMINISTIC NEGATION FLAG: true" in call["user"]
    assert "(hits: however)" in call["user"]
    assert QUESTION in call["user"]
    # $schema is substituted; the literal placeholder would leave the model schema-blind.
    assert '"flaw_category"' in call["system"]
    assert "$schema" not in call["system"]


def test_empty_batch_makes_no_call(cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCritic(verdict_json("PASS", "NONE"))
    monkeypatch.setattr(critic_agent, "structured_call", fake)

    verdicts, packets = audit([], QUESTION, {}, {}, cfg)

    assert (verdicts, packets) == ({}, [])
    assert fake.calls == []


def test_missing_parent_fails_loudly_instead_of_auditing_a_quote(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeCritic(verdict_json("PASS", "NONE"))
    monkeypatch.setattr(critic_agent, "structured_call", fake)

    with pytest.raises(ValueError, match="parent chunk"):
        audit([make_claim()], QUESTION, {}, {"c01": make_gate_a()}, cfg)
