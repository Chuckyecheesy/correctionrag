"""Gate A — the deterministic proof (spec.md §11.2).

Pure Python: no model, no I/O, no randomness, no locale dependence. It answers two
questions and nothing else:

1. Is the quote real, and is it really from the cited parent? (A1-A3)
2. Are the claim's numbers and named entities identical to the parent's? (A4)

A5 is advisory: a lexical negation hit sets ``negation_flag`` and never fails a claim on its
own. "However" is normal prose, and a false-positive-prone detector would destroy recall;
the flag tells Gate C where to look.

Every step runs even when an earlier one failed, so one retry can be told about every
defect at once. ``passed`` is simply "no failures".
"""

from __future__ import annotations

import re
from typing import Literal

from rapidfuzz import fuzz

from config import AppConfig
from constants import NEGATION_TERMS
from models import AtomicClaim, GateACode, GateAFailure, GateAResult, ParentChunk
from verification.atoms import missing_atoms
from verification.normalization import normalize, normalize_with_map

_NEGATION_PATTERNS = tuple(
    (term, re.compile(rf"(?<!\w){re.escape(term)}(?!\w)")) for term in NEGATION_TERMS
)


def gate_a(claim: AtomicClaim, parent: ParentChunk, cfg: AppConfig) -> GateAResult:
    """Run A1-A5 for one claim against its cited parent."""
    quote_norm = normalize(claim.quote)
    parent_norm, mapping = normalize_with_map(parent.text)

    failures: list[GateAFailure] = []
    evidence_missing = False
    quote_match: Literal["EXACT", "FUZZY", "NONE"] = "NONE"
    ratio = 0.0

    # A1 - quote length.
    if len(quote_norm) < cfg.gates.quote_min_chars:
        failures.append(
            _failure(
                GateACode.QUOTE_TOO_SHORT,
                f"normalised quote is {len(quote_norm)} chars, below the "
                f"{cfg.gates.quote_min_chars}-char minimum",
            )
        )
        evidence_missing = True
    elif len(quote_norm) > cfg.gates.quote_max_chars:
        failures.append(
            _failure(
                GateACode.QUOTE_TOO_LONG,
                f"normalised quote is {len(quote_norm)} chars, above the "
                f"{cfg.gates.quote_max_chars}-char maximum",
            )
        )

    # A2 - verbatim containment, then the specified fuzzy tolerance. The alignment is
    # computed once: its score is partial_ratio and its span locates the raw offsets that
    # A5 needs, so a 6 KB parent is not scanned twice.
    offsets: tuple[int, int] | None = None
    if quote_norm and quote_norm in parent_norm:
        quote_match = "EXACT"
        ratio = 100.0
        start = parent_norm.find(quote_norm)
        offsets = (mapping[start], mapping[start + len(quote_norm) - 1] + 1)
    elif quote_norm:
        alignment = fuzz.partial_ratio_alignment(quote_norm, parent_norm)
        ratio = float(alignment.score) if alignment is not None else 0.0
        if ratio >= cfg.gates.quote_partial_ratio:
            quote_match = "FUZZY"
        else:
            failures.append(
                _failure(
                    GateACode.QUOTE_NOT_FOUND,
                    f"quote is absent from the parent (partial_ratio {ratio:.2f} < "
                    f"{cfg.gates.quote_partial_ratio})",
                )
            )
            evidence_missing = True
        if alignment is not None and alignment.dest_end > alignment.dest_start:
            offsets = (
                mapping[alignment.dest_start],
                mapping[alignment.dest_end - 1] + 1,
            )

    # A3 - the claim must cite the parent it is being checked against.
    if claim.parent_id != parent.parent_id:
        failures.append(
            _failure(
                GateACode.EVIDENCE_PARENT_MISMATCH,
                f"claim cites {claim.parent_id}, checked against {parent.parent_id}",
            )
        )
        evidence_missing = True

    # A4 - exact number/entity parity with the full parent text.
    missing_numbers, missing_entities = missing_atoms(
        f"{claim.point} {claim.interpretation}",
        parent.text,
        normalized_parent=parent_norm,
    )
    if missing_numbers or missing_entities:
        failures.append(
            GateAFailure(
                code=GateACode.FACT_PARITY_MISMATCH,
                detail=_clip(
                    "claim atoms absent from the parent: numbers "
                    f"{missing_numbers}, entities {missing_entities}; a bare fraction is not "
                    "the same atom as a percentage and k/m are not multipliers"
                ),
                missing_atoms=[*missing_numbers, *missing_entities],
            )
        )
        # Numeric gaps may be fixed by a different parent; an invented name rarely is.
        # OR, not assign: a missing quote (A2) or mismatched parent (A3) already proved
        # the evidence gap, and A4 must not erase it just because the point also names
        # an invented entity — that would deny the claim its one repair retrieval.
        evidence_missing = evidence_missing or (
            bool(missing_numbers) and not missing_entities
        )

    # A5 - advisory negation scan around the matched quote in the raw parent text.
    negation_hits: list[str] = []
    if offsets is not None:
        start, end = offsets
        window = parent.text[
            max(0, start - cfg.gates.negation_window) : end + cfg.gates.negation_window
        ]
        negation_hits = [
            term for term, pattern in _NEGATION_PATTERNS if pattern.search(window)
        ]

    return GateAResult(
        claim_id=claim.claim_id,
        passed=not failures,
        quote_match=quote_match,
        partial_ratio=ratio,
        negation_flag=bool(negation_hits),
        negation_hits=negation_hits,
        failures=failures,
        evidence_missing=evidence_missing,
    )


def _failure(code: GateACode, detail: str) -> GateAFailure:
    return GateAFailure(code=code, detail=_clip(detail), missing_atoms=[])


def _clip(detail: str) -> str:
    return detail if len(detail) <= 400 else detail[:397] + "..."
