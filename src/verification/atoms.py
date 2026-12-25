"""Atom extraction for Gate A fact parity (spec.md §11.2 A4).

An atom is a number with a unit class, or a capitalised entity span. Comparison is exact:
``1,500`` equals ``1500``, ``12 percent`` equals ``12%``, and ``0.12`` never equals ``12%``
because a bare fraction cannot be proven to be a share of the same whole. There is no
tolerance — a verifier that accepts "about 12%" for "12%" is not a verifier.

Deliberate exclusions: ``k`` and ``m`` are not multipliers (they collide with km, ms, m),
and a year is compared as an ordinary Decimal; the YEAR tag only makes ``missing_atoms``
read ``["2020"]`` instead of ``["2020 SCALAR"]``.

Format normalisation is representation-only:

- an abbreviated year range (``2007 -- 11``, ``2007-08``) compares as its expanded year
  (``2011``, ``2008``);
- a small spelled-out integer in the parent (``two seasons``) satisfies the same value as
  a digit (``2 seasons``);
- entity matching is case-insensitive, diacritic-folded and boundary-aware, strips the
  possessive ``'s`` from the claim token, accepts either side of ``X 's``/``X's``/``X``,
  and may satisfy a hyphenated span part by part (``Russia-Turkey`` from ``Russia`` and
  ``Turkey``);
- clitics whose base is a common sentence word (``It's``, ``You're``) are not entities.
"""

from __future__ import annotations

import re
import unicodedata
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
_PERCENT_UNITS = frozenset({"percent", "%", "percentage"})
_SPACE = re.compile(r"\s+")
_CONTRACTION = re.compile(r"^(?P<base>.+?)['\u2019](?:s|re|ve|ll|d|m)$", re.IGNORECASE)
_YEAR_RANGE_PREFIX = re.compile(
    r"(?<![\d])((?:19|20)\d{2})\s*[-\u2013\u2014]{1,3}\s*$"
)
_NUMBER_WORDS: dict[int, tuple[str, ...]] = {
    0: ("zero",),
    1: ("one",),
    2: ("two",),
    3: ("three",),
    4: ("four",),
    5: ("five",),
    6: ("six",),
    7: ("seven",),
    8: ("eight",),
    9: ("nine",),
    10: ("ten",),
    11: ("eleven",),
    12: ("twelve",),
    13: ("thirteen",),
    14: ("fourteen",),
    15: ("fifteen",),
    16: ("sixteen",),
    17: ("seventeen",),
    18: ("eighteen",),
    19: ("nineteen",),
    20: ("twenty",),
    30: ("thirty",),
    40: ("forty",),
    50: ("fifty",),
    60: ("sixty",),
    70: ("seventy",),
    80: ("eighty",),
    90: ("ninety",),
}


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


def _fold(text: str) -> str:
    """Fold diacritics so ``Franc\u0327ois`` and ``François`` compare equal."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _token_forms(token: str) -> list[str]:
    """The token itself plus its possessive/clitic base, for matching."""
    forms = [token]
    match = _CONTRACTION.fullmatch(token)
    if match is not None:
        forms.append(match.group("base"))
    if token.endswith("'"):
        forms.append(token[:-1])
    return forms


def _is_common_token(token: str) -> bool:
    """True when the token or its clitic base is a common sentence word."""
    return any(form.casefold() in COMMON_SENTENCE_WORDS for form in _token_forms(token))


def _canonical(number: Decimal, unit: str) -> tuple[Decimal, str]:
    if unit in _PERCENT_UNITS:
        return number, "PERCENT"
    multiplier = _MULTIPLIERS.get(unit)
    if multiplier is not None:
        return number * multiplier, "SCALAR"
    return number, "SCALAR"


def _expanded_year(prefix: str, value: int) -> int | None:
    """Expand a two-digit year suffix after a four-digit year and a dash."""
    match = _YEAR_RANGE_PREFIX.search(prefix)
    if match is None:
        return None
    first = int(match.group(1))
    year = (first // 100) * 100 + value
    if value < first % 100:
        year += 100
    return year


def extract_number_atoms(text: str) -> list[NumberAtom]:
    atoms: list[NumberAtom] = []
    for match in NUMBER_RE.finditer(text):
        value_text = match.group("value")
        frac = match.group("frac")
        sign = match.group("sign") or ""
        unit_raw = match.group("unit") or ""
        unit = unit_raw.casefold()
        if not frac and not sign and not unit and len(value_text) == 2:
            expanded = _expanded_year(text[: match.start()], int(value_text))
            if expanded is not None:
                atoms.append(
                    NumberAtom(
                        (Decimal(expanded).normalize(), "SCALAR"),
                        str(expanded),
                        True,
                    )
                )
                continue
        digits = value_text.replace(",", "")
        number = Decimal(f"{sign}{digits}" + (f".{frac}" if frac else ""))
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


def _number_word_keys(text: str) -> set[tuple[Decimal, str]]:
    """Small integers spelled out in the parent, as digit-equivalent keys."""
    words = {match.group(0).casefold() for match in re.finditer(r"[A-Za-z]+", text)}
    return {
        (Decimal(value).normalize(), "SCALAR")
        for value, forms in _NUMBER_WORDS.items()
        if any(form in words for form in forms)
    }


def extract_entity_spans(text: str) -> list[EntitySpan]:
    """Capitalised tokens joined across ``CONNECTORS`` into maximal spans."""
    folded = _fold(text)
    tokens = [
        (match.group(0), match.start(), match.end())
        for match in ENTITY_TOKEN_RE.finditer(folded)
        if not _is_common_token(match.group(0))
    ]
    spans: list[list[str]] = []
    current: list[str] = []
    previous_end = 0
    for token, start, end in tokens:
        gap = _SPACE.sub(" ", folded[previous_end:start]).strip().casefold()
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


def _token_present(token: str, folded_parent: str) -> bool:
    for form in _token_forms(token):
        pattern = rf"(?<!\w){re.escape(form)}(?:\s*['\u2019]s)?(?!\w)"
        if re.search(pattern, folded_parent, re.IGNORECASE) is not None:
            return True
    return False


def _span_present(span: EntitySpan, folded_parent: str) -> bool:
    if all(_token_present(token, folded_parent) for token in span.tokens):
        return True
    parts = [part for token in span.tokens for part in token.split("-") if part]
    return len(parts) > len(span.tokens) and all(
        _token_present(part, folded_parent) for part in parts
    )


def entity_token_present(token: str, normalized_parent: str) -> bool:
    return _token_present(token, _fold(normalized_parent))


def missing_atoms(
    claim_text: str, parent_text: str, *, normalized_parent: str | None = None
) -> tuple[list[str], list[str]]:
    """Numbers absent from the parent, then entity spans absent from it.

    ``normalized_parent`` lets Gate A reuse the normalised text and offset map it already
    built; normalisation is a Python-level pass and this function runs per claim.
    """
    parent_norm = normalized_parent if normalized_parent is not None else normalize(parent_text)
    parent_keys = {atom.key for atom in extract_number_atoms(parent_norm)}
    parent_keys |= _number_word_keys(parent_norm)
    missing_numbers: list[str] = []
    for atom in extract_number_atoms(claim_text):
        if atom.key not in parent_keys and atom.label not in missing_numbers:
            missing_numbers.append(atom.label)

    folded_parent = _fold(parent_norm)
    missing_entities: list[str] = []
    for span in extract_entity_spans(claim_text):
        if _span_present(span, folded_parent):
            continue
        if span.label not in missing_entities:
            missing_entities.append(span.label)
    return missing_numbers, missing_entities
