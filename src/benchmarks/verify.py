"""Gate A + Gate B verifier adapter for benchmark claims (spec.md §18.1)."""

from __future__ import annotations

from benchmarks.claims import parent_for_context
from benchmarks.records import Verifier
from config import AppConfig
from models import AtomicClaim
from verification import nli_gate
from verification.deterministic import gate_a


def build_claim_verifier(cfg: AppConfig) -> Verifier:
    """Return a callable that accepts a claim when Gates A and B both pass.

    Gate C is not run in verifier mode: annotated spans and summary sentences carry
    no separate interpretation for the critic to judge (spec.md §18.1, §18.3).
    """

    def verify(claim: AtomicClaim, context: str) -> bool:
        parent = parent_for_context(context)
        if not gate_a(claim, parent, cfg).passed:
            return False
        nli_gate.get_nli(cfg)
        result = nli_gate.score_claims([claim], cfg)[0]
        return result.passed

    return verify
