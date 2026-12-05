"""Gate B must see the whole pair, not a truncated premise (spec.md §11.3).

Both NLI checkpoints are 512-position models and ``models.nli.max_length`` is parity-locked,
so the only lever is the quote cap. These tests pin the arithmetic that made 1200 unsafe.
"""

from __future__ import annotations

import pytest

import constants as C
from config import load_preset
from models import AtomicClaim
from verification.nli_window import pair_fits_window, worst_case_pair_tokens


@pytest.mark.parametrize("preset", ["lite", "full"])
def test_largest_legal_claim_fits_the_window_at_the_char_floor(preset: str) -> None:
    """``MAX_QUOTE_CHARS`` + ``MAX_POINT_CHARS`` is the biggest pair the schema admits."""
    max_length = load_preset(preset).models.nli.max_length
    assert worst_case_pair_tokens() <= max_length


def test_the_old_quote_cap_could_not_have_fitted() -> None:
    """1200 + 400 chars is 800 tokens at the floor: the premise would have been cut."""
    old_pair_tokens = (
        (1200 + C.MAX_POINT_CHARS) // C.NLI_WINDOW_CHARS_PER_TOKEN
        + C.NLI_PAIR_SPECIAL_TOKENS
    )
    assert old_pair_tokens > 512


def test_a_second_quote_could_not_fit_the_window() -> None:
    """The one-quote bound is load-bearing: 2 x 600 + 400 chars is 804 tokens."""
    assert worst_case_pair_tokens(2) > load_preset("lite").models.nli.max_length


def test_schema_admits_exactly_the_sized_number_of_quotes() -> None:
    """Sizing assumes one premise quote, so the schema must not allow a second."""
    prop = AtomicClaim.model_json_schema()["properties"]["evidence"]
    assert (prop["minItems"], prop["maxItems"]) == (1, C.MAX_EVIDENCE_PER_CLAIM)


def test_the_shipped_cap_leaves_headroom() -> None:
    """Fitting by one token would break on any tokenizer drift, so require margin."""
    assert worst_case_pair_tokens() < load_preset("lite").models.nli.max_length


@pytest.mark.parametrize(
    ("premise", "hypothesis", "fits"),
    [
        (509, 0, True),
        (0, 509, True),
        (510, 0, False),
        (0, 510, False),
        (300, 200, True),
        (310, 200, False),
    ],
)
def test_pair_boundary_is_exact(premise: int, hypothesis: int, fits: bool) -> None:
    assert pair_fits_window(premise, hypothesis, 512) is fits
