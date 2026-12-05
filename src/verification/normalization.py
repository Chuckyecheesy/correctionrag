"""Offset-preserving normalisation for Gate A (spec.md §11.1).

NFC, curly quotes to ASCII, en/em dashes to ``-``, non-breaking and thin spaces to a plain
space, then every whitespace run collapsed to one space and stripped. Deliberately **no**
lowercasing, stemming, punctuation removal or stopword removal: case and punctuation carry
meaning in clinical and legal text ("No" vs "no", "0.5" vs "0,5").

``normalize_with_map`` keeps, for each normalised character, the index of the raw character
it came from. Gate A needs that to measure the ±200-character negation window in the
author's text rather than in a whitespace-collapsed facsimile.
"""

from __future__ import annotations

import unicodedata

_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",  # left single quote
        "\u2019": "'",  # right single quote / apostrophe
        "\u201c": '"',  # left double quote
        "\u201d": '"',  # right double quote
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u00a0": " ",  # no-break space
        "\u2009": " ",  # thin space
        "\u202f": " ",  # narrow no-break space
    }
)


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalised text plus the raw index of each normalised character."""
    out: list[str] = []
    index: list[int] = []
    pending_space: int | None = None
    for position, raw in enumerate(text):
        char = unicodedata.normalize("NFC", raw).translate(_TRANSLATION)
        if char.isspace():
            if pending_space is None:
                pending_space = position
            continue
        if pending_space is not None and out:
            out.append(" ")
            index.append(pending_space)
        pending_space = None
        out.append(char)
        index.append(position)
    return "".join(out), index


def normalize(text: str) -> str:
    """The normalised form used by containment, parity and quoting."""
    return normalize_with_map(text)[0]
