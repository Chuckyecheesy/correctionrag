"""Drafter prompts reject attribution openers and restated interpretations."""

from __future__ import annotations

from prompts import render
from verification import critic_agent


def test_drafter_and_retry_prompts_require_a_real_interpretation() -> None:
    drafter = render("pei_drafter", max_claims="4", schema="{}")
    retry = render(
        "pei_drafter_retry",
        attempt="2",
        max_attempts="3",
        packets_json="[]",
        locked_claims_json="[]",
    )

    for prompt in (drafter, retry):
        assert "The evidence" in prompt
        assert "The policy" in prompt
        assert "According to" in prompt
        assert "as stated in the evidence" in prompt
        assert "as the evidence states" in prompt
        assert "The fact that" in prompt
        assert "The 30 days apply after delivery" in prompt
        assert "do not repeat the point" in prompt.lower()

    assert "so what" in drafter
    assert "modality word" in drafter
    assert "usually" in drafter
    assert "as the evidence confirms" in drafter
    assert "as the evidence confirms" in retry
    assert "dropped modality" in retry
    assert "SIMPLE FACT INTERPRETATION" in drafter
    assert "FINAL INTERPRETATION CHECK" in drafter
    assert "The 2-year period is the length of warranty coverage" in drafter
    assert "new interpretation" in retry
    assert "The 2-year period is the length of warranty coverage" in retry
    assert "SCOPE_OVERREACH" in retry
    assert len(critic_agent.RESTATEMENT_HINT) <= 300
    assert "so what" in critic_agent.RESTATEMENT_HINT
    assert "The evidence" in critic_agent.RESTATEMENT_HINT


def test_drafter_prompt_does_not_copy_the_shipping_fixture_sentence() -> None:
    drafter = render("pei_drafter", max_claims="4", schema="{}")

    assert "Orders placed before 2 p.m. local time" not in drafter
    assert "usually leave the warehouse the same day" not in drafter


def test_critic_prompt_keeps_scope_overreach_narrow() -> None:
    critic = render("critic_agent", schema="{}")

    assert "SCOPE_OVERREACH CHECK" in critic
    assert "does not widen the claim" in critic
    assert "mice to patients" in critic
    assert "as the evidence states" in critic
