"""Gate B window arithmetic (spec.md §11.3).

Premise and hypothesis share one 512-position window — ``[CLS] premise [SEP] hypothesis
[SEP]`` — because both NLI checkpoints cap there (DeBERTa-v3-large has 512 positions) and
``models.nli.max_length`` is parity-locked across presets. A premise-only check is the
original bug: a 1200-character quote plus a 400-character point is 1600 characters, and
``truncation=True`` then cut the premise and scored an entailment the claim never had.

``pair_fits_window`` is the check the gate runs on the real tokenizer *before* the forward
pass, so an over-long pair fails as ``NLI_INPUT_TOO_LONG`` instead of being silently
shortened. ``worst_case_pair_tokens`` is the design proof that the character caps in
``constants`` keep ordinary claims away from that failure.
"""

from __future__ import annotations

import math

from constants import (
    MAX_EVIDENCE_PER_CLAIM,
    MAX_POINT_CHARS,
    MAX_QUOTE_CHARS,
    NLI_PAIR_SPECIAL_TOKENS,
    NLI_WINDOW_CHARS_PER_TOKEN,
)


def pair_fits_window(premise_tokens: int, hypothesis_tokens: int, max_length: int) -> bool:
    """True when the encoded pair fits the window, counting the three special tokens."""
    return premise_tokens + hypothesis_tokens + NLI_PAIR_SPECIAL_TOKENS <= max_length


def worst_case_pair_tokens(evidence_count: int = MAX_EVIDENCE_PER_CLAIM) -> int:
    """Tokens the largest legal claim can occupy at ``NLI_WINDOW_CHARS_PER_TOKEN``.

    ``evidence_count`` defaults to what the schema allows (one quote). It is a parameter so
    the tests can show that the second quote the old schema admitted would not fit — the
    cardinality bound is load-bearing, not cosmetic.
    """
    quotes = evidence_count * MAX_QUOTE_CHARS + max(evidence_count - 1, 0)  # join spaces
    chars = quotes + MAX_POINT_CHARS
    return math.ceil(chars / NLI_WINDOW_CHARS_PER_TOKEN) + NLI_PAIR_SPECIAL_TOKENS
