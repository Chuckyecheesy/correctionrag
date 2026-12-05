"""The prompt guard must mirror Ollama's real truncation point (spec.md §3.2).

Ollama's runner truncates at ``num_ctx - (num_ctx - num_keep) / 2`` — about half the
configured window — and stays silent. The old guard compared ``len(prompt) / 4`` against
``0.6 * num_ctx``: above the real limit and on an optimistic token count.
"""

from __future__ import annotations

import pytest

import constants as C
from config import load_preset
from errors import ContextBudgetExceeded
from llm.budget import (
    PROMPT_COUNT_SLACK,
    assert_not_truncated,
    assert_prompt_fits,
    estimated_prompt_tokens,
    ollama_prompt_limit,
    usable_prompt_tokens,
)

NUM_CTX = 16384


def test_shift_limit_matches_the_figure_ollama_logs() -> None:
    """Ollama's own log for num_ctx=1024 with num_keep=4 reports limit=514."""
    assert ollama_prompt_limit(1024) == 514
    assert ollama_prompt_limit(NUM_CTX) == 8194
    assert ollama_prompt_limit(NUM_CTX) < NUM_CTX * 0.6


def test_budget_reserves_the_safety_margin() -> None:
    assert usable_prompt_tokens(NUM_CTX) == (
        ollama_prompt_limit(NUM_CTX) - C.PROMPT_SAFETY_TOKENS
    )


def test_presets_share_one_budget() -> None:
    for preset in ("lite", "full"):
        cfg = load_preset(preset)
        for role in (cfg.models.drafter, cfg.models.critic, cfg.models.rewriter):
            assert usable_prompt_tokens(role.num_ctx) == 7938


def test_a_prompt_inside_the_budget_passes() -> None:
    prompt = "x" * (7938 * C.PROMPT_CHARS_PER_TOKEN)
    assert estimated_prompt_tokens(prompt) == 7938
    assert assert_prompt_fits(prompt, num_ctx=NUM_CTX) == 7938


def test_one_char_over_the_budget_raises() -> None:
    prompt = "x" * (7938 * C.PROMPT_CHARS_PER_TOKEN + 1)
    with pytest.raises(ContextBudgetExceeded):
        assert_prompt_fits(prompt, num_ctx=NUM_CTX)


def test_guard_rejects_what_the_old_formula_accepted() -> None:
    """The old rule accepted any prompt under 39,321 chars; the runner takes 8,194 tokens."""
    prompt = "x" * 30_000
    assert len(prompt) / 4 <= 0.6 * NUM_CTX  # old guard: accepted
    with pytest.raises(ContextBudgetExceeded):  # new guard: rejected
        assert_prompt_fits(prompt, num_ctx=NUM_CTX)


def test_post_call_count_within_one_of_the_limit_means_truncation() -> None:
    """Measured case: limit=2,051, prompt_eval_count=2,050, prompt silently shortened."""
    limit = ollama_prompt_limit(NUM_CTX)
    assert_not_truncated(limit - 1 - PROMPT_COUNT_SLACK, num_ctx=NUM_CTX)
    with pytest.raises(ContextBudgetExceeded):
        assert_not_truncated(limit - PROMPT_COUNT_SLACK, num_ctx=NUM_CTX)
    with pytest.raises(ContextBudgetExceeded):
        assert_not_truncated(limit, num_ctx=NUM_CTX)


def test_missing_prompt_eval_count_fails_closed() -> None:
    """No field is not proof of no truncation: an absent count must reject the response."""
    with pytest.raises(ContextBudgetExceeded, match="no prompt_eval_count"):
        assert_not_truncated(None, num_ctx=NUM_CTX)


def test_admitted_prompt_can_never_look_truncated_afterwards() -> None:
    """The pre-call budget and the post-call boundary must not contradict each other."""
    assert usable_prompt_tokens(NUM_CTX) < ollama_prompt_limit(NUM_CTX) - PROMPT_COUNT_SLACK
