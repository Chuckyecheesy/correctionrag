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
