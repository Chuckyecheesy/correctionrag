"""Per-claim draft validation (spec.md §10.2).

The envelope is the only thing validated as a whole. Each claim is then coerced on its own,
so one over-length point costs one packet instead of the whole draft — the failure mode
that would otherwise discard three sound claims and re-run a minutes-long CPU generation.

Order is load-bearing and follows the spec table: length normalisation happens *before*
``AtomicClaim.model_validate``, because the schema's ``max_length`` would reject the claim
before the truncation policy could apply. Length limits are read from ``constants`` (the
pre-validation repair path), while the validator reads its own literals; ``spec.md §21.1``
requires the pair to agree.

Truncation is narrow on purpose. A repair that drops a qualifier changes truth conditions
and manufactures the fabrication the funnel exists to catch, so the policy refuses instead
of cutting — and a truncated claim still faces all three gates. Truncation is not a retry
trigger: the attempt produced usable claims, so nothing here touches ``retry_count``.

Fingerprint dedupe against ``locked_claims`` (stage 2, step 8) is not performed here: it is
part of the retry merge, which owns ``locked + new`` (spec.md §10.3), and ``parse_draft``
does not receive the locked claims.
"""

from __future__ import annotations

import re
from typing import Any, Final, Literal, NamedTuple

from pydantic import ValidationError

from config import AppConfig
from constants import (
    MAX_INTERPRETATION_CHARS,
    MAX_POINT_CHARS,
    MIN_INTERPRETATION_CHARS,
    MIN_POINT_CHARS,
    SENTENCE_TERMINATORS,
    TRUNCATION_QUALIFIERS,
    TRUNCATION_TOLERANCE_CHARS,
)
from errors import SchemaViolation
from models import (
    AtomicClaim,
    DraftParseResult,
    FailurePacket,
    FieldTruncation,
    PEIDraftOutput,
    RawDraftOutput,
    SchemaCode,
)

_WHITESPACE: Final = re.compile(r"\s+")
_QUALIFIERS: Final = tuple(
    (qualifier, re.compile(rf"(?<!\w){re.escape(qualifier)}(?!\w)"))
    for qualifier in TRUNCATION_QUALIFIERS
)
_DRAFT_LABEL: Final = "draft"


class _LengthSpec(NamedTuple):
    field: Literal["point", "interpretation"]
    limit: int
    minimum: int


_LENGTH_SPECS: Final = (
    _LengthSpec("point", MAX_POINT_CHARS, MIN_POINT_CHARS),
    _LengthSpec("interpretation", MAX_INTERPRETATION_CHARS, MIN_INTERPRETATION_CHARS),
)


class _LengthDecision(NamedTuple):
    text: str
    truncation: FieldTruncation | None
    refusal: SchemaCode | None
    detail: str


class _Admitted(NamedTuple):
    claim: AtomicClaim
    truncations: list[FieldTruncation]
    order: int


# ------------------------------------------------------------------------------ helpers


def _squash(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def _clip(text: str, limit: int) -> str:
    """FailurePacket fields are length-bounded; never let a diagnostic raise."""
    squashed = _squash(text)
    if len(squashed) <= limit:
        return squashed
    return squashed[: limit - 3] + "..."


def _packet(
    claim_id: str,
    code: SchemaCode,
    detail: str,
    *,
    repair_hint: str,
    repairable: bool = True,
) -> FailurePacket:
    return FailurePacket(
        claim_id=claim_id,
        origin="SCHEMA",
        code=code.value,
        detail=_clip(detail, 400),
        repairable=repairable,
        repair_hint=_clip(repair_hint, 300),
    )


def _label(element: Any, index: int) -> str:
    """The model's id when it has one, otherwise a diagnostic label that cannot collide."""
    if isinstance(element, dict):
        claim_id = element.get("claim_id")
        if isinstance(claim_id, str) and claim_id:
            return claim_id
    return f"claim[{index}]"


def _last_sentence_end(text: str, limit: int) -> int | None:
    """Index of the last sentence terminator in ``text[:limit]``, or None."""
    window = text[:limit]
    best: int | None = None
    for terminator in SENTENCE_TERMINATORS:
        index = window.rfind(terminator)
        if index != -1 and (best is None or index > best):
            best = index
    return best


def _dropped_qualifier(tail: str) -> str | None:
    haystack = _squash(tail).casefold()
    for qualifier, pattern in _QUALIFIERS:
        if pattern.search(haystack):
            return qualifier
    return None


def _normalise_length(
    spec: _LengthSpec, text: str, *, claim_id: str
) -> _LengthDecision:
    """Apply the §10.2.1 table to one field: keep, truncate, or refuse."""
    if len(text) <= spec.limit:
        return _LengthDecision(text, None, None, "")

    if len(text) > spec.limit + TRUNCATION_TOLERANCE_CHARS:
        return _LengthDecision(
            text,
            None,
            SchemaCode.FIELD_OVERLENGTH,
            f"{spec.field} is {len(text)} chars, beyond the "
            f"{spec.limit + TRUNCATION_TOLERANCE_CHARS}-char repair window for a "
            f"{spec.limit}-char limit",
        )

    boundary = _last_sentence_end(text, spec.limit)
    if boundary is None:
        return _LengthDecision(
            text,
            None,
            SchemaCode.FIELD_OVERLENGTH_FRAGMENT,
            f"{spec.field} is {len(text)} chars and has no sentence boundary in its "
            f"first {spec.limit} chars",
        )

    tail = text[boundary + 1 :]
    qualifier = _dropped_qualifier(tail)
    if qualifier is not None:
        return _LengthDecision(
            text,
            None,
            SchemaCode.FIELD_OVERLENGTH_QUALIFIER,
            f"truncating {spec.field} at {boundary + 1} chars would drop the qualifier "
            f"{qualifier!r}",
        )

    kept = text[: boundary + 1].rstrip()
    if len(kept) < spec.minimum:
        return _LengthDecision(
            text,
            None,
            SchemaCode.FIELD_OVERLENGTH_FRAGMENT,
            f"the last boundary leaves {len(kept)} chars of {spec.field}, below the "
            f"{spec.minimum}-char minimum",
        )

    return _LengthDecision(
        kept,
        FieldTruncation(
            claim_id=claim_id,
            field=spec.field,
            original_chars=len(text),
            kept_chars=len(kept),
        ),
        None,
        "",
    )


def _prepare(
    element: dict[str, Any], label: str, packets: list[FailurePacket]
) -> tuple[dict[str, Any], list[FieldTruncation]] | None:
    """Normalise lengths on a copy, or record a refusal and return None."""
    prepared = dict(element)
    truncations: list[FieldTruncation] = []
    for spec in _LENGTH_SPECS:
        value = prepared.get(spec.field)
        if not isinstance(value, str):
            # A missing or non-string field is a schema defect for model_validate to report.
            continue
        decision = _normalise_length(spec, value, claim_id=label)
        if decision.refusal is not None:
            packets.append(
                _packet(
                    label,
                    decision.refusal,
                    decision.detail,
                    repair_hint=f"Rewrite {spec.field} within {spec.limit} chars "
                    "without dropping a qualifier or ending mid-sentence.",
                )
            )
            return None
        if decision.truncation is not None:
            truncations.append(decision.truncation)
        prepared[spec.field] = decision.text
    return prepared, truncations


# --------------------------------------------------------------------------- entrypoint


def parse_draft(
    raw: str, selected_parent_ids: set[str], cfg: AppConfig
) -> DraftParseResult:
    """Parse one drafter response. Raises only on envelope failure.

    Envelope failure raises ``SchemaViolation`` (the caller turns it into one repairable
    ``ENVELOPE_UNPARSEABLE`` packet); every claim-level defect is instead recorded as a
    ``FailurePacket`` while its siblings continue.
    """
    try:
        envelope = RawDraftOutput.model_validate_json(raw)
    except ValidationError as exc:
        raise SchemaViolation(f"draft envelope is unusable: {exc}") from exc

    # The contract bounds aspects at six; claims are never silently capped, only aspects.
    aspects = envelope.unanswerable_aspects[:6]

    if not envelope.claims:
        if envelope.unanswerable_aspects:
            # Honest refusal: the evidence does not answer the question. Retrying this
            # would pressure the model to manufacture claims (spec.md §10.2).
            return DraftParseResult(
                draft=PEIDraftOutput(claims=[], unanswerable_aspects=aspects)
            )
        return DraftParseResult(
            draft=PEIDraftOutput(claims=[]),
            packets=[
                _packet(
                    _DRAFT_LABEL,
                    SchemaCode.EMPTY_DRAFT,
                    "the draft has no claims and no unanswerable_aspects",
                    repair_hint="Emit at least one claim with verbatim evidence, or name "
                    "the aspects the evidence cannot answer.",
                )
            ],
        )

    packets: list[FailurePacket] = []
    seen_ids: set[str] = set()
    admitted: list[_Admitted] = []

    for index, element in enumerate(envelope.claims):
        label = _label(element, index)
        if not isinstance(element, dict):
            packets.append(
                _packet(
                    label,
                    SchemaCode.CLAIM_SCHEMA_INVALID,
                    f"claim {index} is {type(element).__name__}, not an object",
                    repair_hint="Emit every claim as a JSON object with the schema fields.",
                )
            )
            continue

        prepared = _prepare(element, label, packets)
        if prepared is None:
            continue
        body, truncations = prepared

        try:
            claim = AtomicClaim.model_validate(body)
        except ValidationError as exc:
            packets.append(
                _packet(
                    label,
                    SchemaCode.CLAIM_SCHEMA_INVALID,
                    str(exc),
                    repair_hint="Fix the claim fields; every claim needs a point, an "
                    "interpretation with one verbatim quote, and one parent_id.",
                )
            )
            continue

        if claim.parent_id not in selected_parent_ids:
            packets.append(
                _packet(
                    claim.claim_id,
                    SchemaCode.PARENT_NOT_SELECTED,
                    f"parent_id {claim.parent_id} was not retrieved for this question",
                    repair_hint="Cite a parent_id from the evidence blocks in the prompt.",
                )
            )
            continue

        if claim.claim_id in seen_ids:
            packets.append(
                _packet(
                    claim.claim_id,
                    SchemaCode.DUPLICATE_CLAIM_ID,
                    f"claim_id {claim.claim_id} appears more than once in the draft",
                    repair_hint="Give every claim a distinct claim_id.",
                )
            )
            continue
        seen_ids.add(claim.claim_id)
        admitted.append(_Admitted(claim, truncations, index))

    kept = _drop_extra_claims_per_parent(admitted, packets)
    accepted = _cap_claims_per_draft(kept, cfg.limits.max_claims_per_draft, packets)

    return DraftParseResult(
        draft=PEIDraftOutput(
            claims=[item.claim for item in accepted], unanswerable_aspects=aspects
        ),
        packets=packets,
        truncations=[t for item in accepted for t in item.truncations],
        raw_claim_count=len(envelope.claims),
        accepted_claim_count=len(accepted),
    )


def _drop_extra_claims_per_parent(
    admitted: list[_Admitted], packets: list[FailurePacket]
) -> list[_Admitted]:
    """Keep the lowest claim_id per parent; the rest cannot be repaired (spec.md §10.2)."""
    by_parent: dict[str, list[_Admitted]] = {}
    for item in admitted:
        by_parent.setdefault(item.claim.parent_id, []).append(item)

    kept: list[_Admitted] = []
    for items in by_parent.values():
        winner = min(items, key=lambda item: item.claim.claim_id)
        kept.append(winner)
        for dropped in items:
            if dropped is winner:
                continue
            packets.append(
                _packet(
                    dropped.claim.claim_id,
                    SchemaCode.CLAIM_LIMIT_EXCEEDED,
                    f"parent {dropped.claim.parent_id} already has claim "
                    f"{winner.claim.claim_id}",
                    repair_hint="Emit one claim per parent chunk.",
                    repairable=False,
                )
            )
    kept.sort(key=lambda item: item.order)
    return kept


def _cap_claims_per_draft(
    kept: list[_Admitted], limit: int, packets: list[FailurePacket]
) -> list[_Admitted]:
    """Keep the first ``limit`` usable claims in draft order; the rest are not repairable."""
    accepted = kept[:limit]
    for excess in kept[limit:]:
        packets.append(
            _packet(
                excess.claim.claim_id,
                SchemaCode.CLAIM_LIMIT_EXCEEDED,
                f"the draft already has {limit} usable claims",
                repair_hint=f"Emit at most {limit} claims per draft.",
                repairable=False,
            )
        )
    return accepted
