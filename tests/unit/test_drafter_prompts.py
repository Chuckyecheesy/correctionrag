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
        assert "The 30 days apply after delivery" in prompt
        assert "do not repeat the point" in prompt.lower()

    assert "so what" in drafter
    assert "new interpretation" in retry
    assert "SCOPE_OVERREACH" in retry
    assert len(critic_agent.RESTATEMENT_HINT) <= 300
    assert "so what" in critic_agent.RESTATEMENT_HINT
    assert "The evidence" in critic_agent.RESTATEMENT_HINT
