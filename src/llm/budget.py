"""Pre-call prompt window guard (spec.md §3.2).

Ollama's runner does not truncate at ``num_ctx``. ``contextShiftPromptLimit`` keeps the
first ``num_keep`` tokens, discards a block from the middle and keeps the tail, at::

    num_ctx - max((num_ctx - num_keep) // 2, 1)

so a 16,384-token window accepts 8,194 prompt tokens, and a 1,024-token window accepts 514
(the number Ollama logs). The request still returns HTTP 200 with ``done_reason=stop``: the
system prompt's first few tokens survive, its rules do not, and the answer is generated from
a prompt the engine never saw in full.

``assert_prompt_fits`` is the pre-call check and ``assert_not_truncated`` is the exact
post-call one, reading ``prompt_eval_count`` from the response. The estimate is deliberately
pessimistic (``PROMPT_CHARS_PER_TOKEN``, not chars/4); the count is what makes it airtight.
"""

from __future__ import annotations

import math

from constants import OLLAMA_NUM_KEEP, PROMPT_CHARS_PER_TOKEN, PROMPT_SAFETY_TOKENS
from errors import ContextBudgetExceeded


def ollama_prompt_limit(num_ctx: int, num_keep: int = OLLAMA_NUM_KEEP) -> int:
    """Prompt length past which Ollama silently drops the middle of the prompt."""
    if num_ctx <= 1:
        return 0
    keep = max(0, min(num_keep, num_ctx - 1))
    return num_ctx - max((num_ctx - keep) // 2, 1)


def estimated_prompt_tokens(prompt: str) -> int:
    """Conservative prompt token count: never fewer than the tokenizer will report."""
    return math.ceil(len(prompt) / PROMPT_CHARS_PER_TOKEN)


def usable_prompt_tokens(num_ctx: int, num_keep: int = OLLAMA_NUM_KEEP) -> int:
    """Prompt budget after the shift limit and the template/estimate safety margin."""
    return max(ollama_prompt_limit(num_ctx, num_keep) - PROMPT_SAFETY_TOKENS, 0)


def assert_prompt_fits(
    prompt: str, *, num_ctx: int, num_keep: int = OLLAMA_NUM_KEEP
) -> int:
    """Raise unless the prompt is provably below Ollama's shift limit. Returns the estimate."""
    estimated = estimated_prompt_tokens(prompt)
    budget = usable_prompt_tokens(num_ctx, num_keep)
    if estimated > budget:
        raise ContextBudgetExceeded(
            f"prompt is ~{estimated} tokens but only {budget} of num_ctx={num_ctx} are "
            f"usable (Ollama truncates above {ollama_prompt_limit(num_ctx, num_keep)})"
        )
    return estimated


def assert_not_truncated(
    prompt_eval_count: int, *, num_ctx: int, num_keep: int = OLLAMA_NUM_KEEP
) -> None:
    """Post-call check: a prompt_eval_count at the shift limit means input was discarded."""
    limit = ollama_prompt_limit(num_ctx, num_keep)
    if prompt_eval_count >= limit:
        raise ContextBudgetExceeded(
            f"prompt_eval_count={prompt_eval_count} reached Ollama's shift limit {limit}: "
            "the middle of the prompt was discarded before inference"
        )
