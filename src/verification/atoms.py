"""Atom extraction for Gate A fact parity (spec.md §11.2 A4).

An atom is a number with a unit class, or a capitalised entity span. Comparison is exact:
``1,500`` equals ``1500``, ``12 percent`` equals ``12%``, and ``0.12`` never equals ``12%``
because a bare fraction cannot be proven to be a share of the same whole. There is no
tolerance — a verifier that accepts "about 12%" for "12%" is not a verifier.

Deliberate exclusions: ``k`` and ``m`` are not multipliers (they collide with km, ms, m),
and a year is compared as an ordinary Decimal; the YEAR tag only makes ``missing_atoms``
read ``["2020"]`` instead of ``["2020 SCALAR"]``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

from constants import (
    COMMON_SENTENCE_WORDS,
    CONNECTORS,
    ENTITY_TOKEN_RE,
    NUMBER_RE,
    YEAR_RE,
)
from verification.normalization import normalize

_YEAR_MIN = 1000
_YEAR_MAX = 2999
_MULTIPLIERS: dict[str, Decimal] = {
    "billion": Decimal(10) ** 9,
    "bn": Decimal(10) ** 9,
    "million": Decimal(10) ** 6,
    "mn": Decimal(10) ** 6,
    "thousand": Decimal(10) ** 3,
}
_PERCENT_UNITS = frozenset({"%", "percent", "percentage"})
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class NumberAtom:
    key: tuple[Decimal, str]  # (Decimal.normalize(), unit class)
    label: str  # as written, for missing_atoms
    # Reporting only: a year compares under the same exact-Decimal rule as any other
    # number, so tagging it never changes the key (1,500 still equals 1500).
    is_year: bool = False


@dataclass(frozen=True, slots=True)
class EntitySpan:
    label: str
    tokens: tuple[str, ...]


def _canonical(number: Decimal, unit: str) -> tuple[Decimal, str]:
    if unit in _PERCENT_UNITS:
        return number, "PERCENT"
    multiplier = _MULTIPLIERS.get(unit)
    if multiplier is not None:
        return number * multiplier, "SCALAR"
    return number, "SCALAR"


def extract_number_atoms(text: str) -> list[NumberAtom]:
    atoms: list[NumberAtom] = []
    for match in NUMBER_RE.finditer(text):
        value_text = match.group("value")
        frac = match.group("frac")
        sign = match.group("sign") or ""
        digits = value_text.replace(",", "")
        number = Decimal(f"{sign}{digits}" + (f".{frac}" if frac else ""))
        unit = (match.group("unit") or "").casefold()
        value, unit_class = _canonical(number, unit)
        label = match.group(0).strip()
        is_year = (
            not unit
            and not sign
            and "," not in value_text
            and YEAR_RE.fullmatch(label) is not None
            and _YEAR_MIN <= int(number) <= _YEAR_MAX
        )
        atoms.append(NumberAtom((value.normalize(), unit_class), label, is_year))
    return atoms


def extract_entity_spans(text: str) -> list[EntitySpan]:
    """Capitalised tokens joined across ``CONNECTORS`` into maximal spans."""
    tokens = [
        (match.group(0), match.start(), match.end())
        for match in ENTITY_TOKEN_RE.finditer(text)
        if match.group(0).casefold() not in COMMON_SENTENCE_WORDS
    ]
    spans: list[list[str]] = []
    current: list[str] = []
    previous_end = 0
    for token, start, end in tokens:
        gap = _SPACE.sub(" ", text[previous_end:start]).strip().casefold()
        if current and gap in CONNECTORS:
            current.append(token)
        else:
            if current:
                spans.append(current)
            current = [token]
        previous_end = end
    if current:
        spans.append(current)
    return [EntitySpan(" ".join(span), tuple(span)) for span in spans]


def entity_token_present(token: str, normalized_parent: str) -> bool:
    pattern = rf"(?<!\w){re.escape(token)}(?!\w)"
    return re.search(pattern, normalized_parent, re.IGNORECASE) is not None


def missing_atoms(
    claim_text: str, parent_text: str, *, normalized_parent: str | None = None
) -> tuple[list[str], list[str]]:
    """Numbers absent from the parent, then entity spans absent from it.

    ``normalized_parent`` lets Gate A reuse the normalised text and offset map it already
    built; normalisation is a Python-level pass and this function runs per claim.
    """
    parent_norm = normalized_parent if normalized_parent is not None else normalize(parent_text)
    parent_keys = {atom.key for atom in extract_number_atoms(parent_norm)}
    missing_numbers: list[str] = []
    for atom in extract_number_atoms(claim_text):
        if atom.key not in parent_keys and atom.label not in missing_numbers:
            missing_numbers.append(atom.label)

    missing_entities: list[str] = []
    for span in extract_entity_spans(claim_text):
        if all(entity_token_present(token, parent_norm) for token in span.tokens):
            continue
        if span.label not in missing_entities:
            missing_entities.append(span.label)
    return missing_numbers, missing_entities
