"""Gate C — the adversarial interpretation critic (spec.md §11.4).

Runs only on claims that already passed Gate A and Gate B. The critic sees the **full**
parent chunk, not just the quote, because its job is the one check the deterministic gates
cannot make: whether the interpretation survives the context the quote was cut from.

Two failure levels, deliberately asymmetric:

- A verdict that fails validation (``PASS`` with a flaw, ``FAIL`` with ``NONE``, malformed
  JSON) is a defect in *one claim*. The drafter can repair it, so it becomes a
  ``CRITIC_ERROR`` packet and the request continues.
- A dead critic is a defect in the *request*. No remaining claim can ever be verified, so
  drafting on would spend the budget on unverifiable text. ``structured_call`` raises
  ``CriticUnavailable`` and this module never catches it.

Verdicts are returned keyed by ``claim_id``: ``CriticVerdict`` deliberately carries no id
(it is also the model-facing schema), so only this layer can bind it to its claim.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import TypeVar

from pydantic import ValidationError

from config import AppConfig
from errors import SchemaViolation
from llm.structured import structured_call
from models import (
    AtomicClaim,
    CriticVerdict,
    FailurePacket,
    FlawCategory,
    GateAResult,
    ParentChunk,
)
from prompts import render

REPAIR_HINT = "Rework the interpretation to remove the named flaw, or drop the claim."
ERROR_HINT = "Re-draft the claim; the critic response was not a usable verdict."
RESTATEMENT_HINT = (
    'Analyze how or why the evidence connects to the point (the "so what"). Do not '
    'open with "The evidence", "The quote", "The policy", "The report", or '
    '"According to", and do not append "as the evidence states". Do not repeat the '
    "point. Or drop the claim."
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
# Function words do not distinguish a point from a restatement of that point.
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
        "from", "has", "have", "in", "into", "is", "it", "its", "of", "on", "or",
        "percent", "percentage", "that", "the", "their", "this", "to", "was", "were",
        "which", "with",
    }
)
# Attribution words that turn a point into "the evidence confirms that <point>".
_WRAPPER_WORDS = frozenset(
    {
        "confirms", "confirm", "demonstrates", "demonstrate", "document", "evidently",
        "evidence", "excerpt", "indicates", "indicate", "passage", "plainly", "proves",
        "prove", "quote", "reports", "report", "says", "show", "shows", "simply",
        "source", "states", "state", "supports", "support", "text",
        "verifies", "verify",
    }
)
# An interpretation that opens by reporting the source describes the evidence instead
# of analyzing how or why it connects to the point.
_ATTRIBUTION_PREFIXES = (
    "the report states",
    "the report says",
    "the report notes",
    "the quote states",
    "the quote says",
    "the quote shows",
    "the evidence states",
    "the evidence shows",
    "the evidence says",
    "the evidence confirms",
    "the source states",
    "the source says",
    "the source notes",
    "the document states",
    "the document says",
    "the text states",
    "the text says",
    "the passage states",
    "it states that",
    "it says that",
    "according to",
)
# An attribution phrase appended to the interpretation (or placed mid-sentence) also
# describes the evidence instead of analyzing the link. Gate C fails it without spending
# a critic call, like the opener check above.
_ATTRIBUTION_PHRASE_RE = re.compile(
    r"\b(?:"
    r"as\s+(?:the\s+)?(?:evidence|quote|report|policy|document|source|text|passage)"
    r"\s+(?:states?|says?|shows?|notes?|confirms?)"
    r"|as\s+(?:stated|shown|noted|reported|said)\s+in\s+the\s+"
    r"(?:evidence|quote|report|policy|document|source|text|passage)"
    r"|according\s+to\s+the\s+"
    r"(?:evidence|quote|report|policy|document|source|text|passage)"
    r"|the\s+(?:evidence|quote|report|policy|document|source|text|passage)"
    r"\s+(?:states?|says?|shows?|notes?|confirms?)"
    r")\b",
    re.IGNORECASE,
)
_T = TypeVar("_T")


def audit(
    claims: list[AtomicClaim],
    question: str,
    parents_by_id: dict[str, ParentChunk],
    a_by_id: dict[str, GateAResult],
    cfg: AppConfig,
) -> tuple[dict[str, CriticVerdict], list[FailurePacket]]:
    """Audit each claim against its full parent; return verdicts by id plus C packets.

    ``CriticUnavailable`` propagates: a request with no critic cannot verify anything.
    """
    system = render(
        "critic_agent",
        schema=json.dumps(CriticVerdict.model_json_schema(), indent=2),
    )
    verdicts: dict[str, CriticVerdict] = {}
    packets: list[FailurePacket] = []

    for claim in claims:
        parent = _required(parents_by_id, claim.parent_id, "parent chunk")
        gate_a = _required(a_by_id, claim.claim_id, "Gate A result")
        if _is_restatement_only(claim):
            verdict = _restatement_verdict(claim)
            packets.append(
                _packet(
                    claim,
                    FlawCategory.UNSUPPORTED_INTERPRETATION.value,
                    verdict.critique,
                    RESTATEMENT_HINT,
                )
            )
            verdicts[claim.claim_id] = verdict
            continue
        try:
            verdict = structured_call(
                role="critic",
                schema=CriticVerdict,
                system=system,
                user=_user(claim, parent, question, gate_a),
                cfg=cfg,
            )
        except (ValidationError, SchemaViolation) as exc:
            verdict = _critic_error(exc)
            packets.append(
                _packet(claim, FlawCategory.CRITIC_ERROR.value, verdict.critique, ERROR_HINT)
            )
        else:
            if verdict.status == "FAIL":
                packets.append(
                    _packet(claim, verdict.flaw_category.value, verdict.critique, REPAIR_HINT)
                )
        verdicts[claim.claim_id] = verdict

    return verdicts, packets


def _user(
    claim: AtomicClaim, parent: ParentChunk, question: str, gate_a: GateAResult
) -> str:
    """Render the audit prompt with the whole parent fenced as data (spec.md §7.4)."""
    return render(
        "critic_agent_user",
        question=question,
        parent_id=parent.parent_id,
        doc=parent.title,
        section=" > ".join(parent.heading_path),
        parent_text=parent.text,
        point=claim.point,
        exact_quote=claim.quote,
        interpretation=claim.interpretation,
        negation_flag=str(gate_a.negation_flag).lower(),
        negation_hits=", ".join(gate_a.negation_hits) if gate_a.negation_hits else "none",
    )


def _is_restatement_only(claim: AtomicClaim) -> bool:
    """True when the interpretation repeats the point instead of building on it.

    Deterministic, so a restatement fails closed without spending a critic call (spec.md
    §11.4). Four shapes are rejected: an attribution opener that describes the evidence
    ("The report states ...", "According to ..."), a trailing attribution phrase such as
    "as the evidence states", a copied point (even with a connector such as "because"),
    and content words that are all already in the point. Whether the remaining text
    analyzes the connection is the critic's judgement.
    """
    interpretation = " ".join(claim.interpretation.casefold().split())
    point = " ".join(claim.point.casefold().split())
    if any(interpretation.startswith(prefix) for prefix in _ATTRIBUTION_PREFIXES):
        return True
    if _ATTRIBUTION_PHRASE_RE.search(interpretation):
        return True
    point_plain = " ".join(_PUNCT_RE.sub(" ", point).split())
    interpretation_plain = " ".join(_PUNCT_RE.sub(" ", interpretation).split())
    if len(point_plain) >= 12 and point_plain in interpretation_plain:
        return True
    point_tokens = set(_WORD_RE.findall(point)) - _STOPWORDS
    interpretation_tokens = (
        set(_WORD_RE.findall(interpretation)) - _STOPWORDS - _WRAPPER_WORDS
    )
    return bool(interpretation_tokens) and interpretation_tokens <= point_tokens


def _restatement_reason(claim: AtomicClaim) -> str:
    """Name the exact restatement shape so the retry can repair it, not guess."""
    interpretation = " ".join(claim.interpretation.casefold().split())
    for prefix in _ATTRIBUTION_PREFIXES:
        if interpretation.startswith(prefix):
            return f'opens with attribution "{prefix}"'
    match = _ATTRIBUTION_PHRASE_RE.search(interpretation)
    if match is not None:
        return f'contains attribution "{match.group(0)}"'
    point_plain = " ".join(_PUNCT_RE.sub(" ", claim.point.casefold()).split())
    interpretation_plain = " ".join(_PUNCT_RE.sub(" ", interpretation).split())
    if len(point_plain) >= 12 and point_plain in interpretation_plain:
        return f'copies the point "{claim.point}"'
    return f'has no content beyond the point "{claim.point}"'


def _restatement_verdict(claim: AtomicClaim) -> CriticVerdict:
    reason = _restatement_reason(claim)
    return CriticVerdict(
        status="FAIL",
        flaw_category=FlawCategory.UNSUPPORTED_INTERPRETATION,
        critique=_clip(
            f"Interpretation repeats the point or describes the evidence: {reason}. "
            "Analyze how or why the evidence connects to the point (the so what).",
            300,
        ),
    )


def _critic_error(exc: Exception) -> CriticVerdict:
    """The claim fails closed with an engine-injected verdict; it never becomes PASS.

    The reason comes from the validation messages, not ``str(exc)``: the latter embeds
    ``input_value``, which would forward the model's malformed JSON into the drafter's
    next prompt (spec.md §12.2).
    """
    if isinstance(exc, ValidationError):
        reason = "; ".join(str(error["msg"]) for error in exc.errors())
    else:
        reason = str(exc)
    critique = _clip(" ".join(f"Critic verdict rejected: {reason}".split()), 300)
    return CriticVerdict(
        status="FAIL",
        flaw_category=FlawCategory.CRITIC_ERROR,
        critique=critique,
    )


def _packet(claim: AtomicClaim, code: str, detail: str, hint: str) -> FailurePacket:
    return FailurePacket(
        claim_id=claim.claim_id,
        origin="C",
        code=code,
        detail=detail,
        evidence_missing=False,
        repairable=True,
        repair_hint=hint,
    )


def _required(mapping: Mapping[str, _T], key: str, what: str) -> _T:
    """Fail closed on a miswired graph: Gate C may not audit a claim it cannot see in full."""
    try:
        return mapping[key]
    except KeyError:
        raise ValueError(f"Gate C has no {what} for {key}") from None


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."
