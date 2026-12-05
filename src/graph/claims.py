"""Claim identity for the retry merge (spec.md §5.1, §12.1).

The model's ``claim_id`` is only unique within one draft. Across attempts the engine keys
on the content instead: ``sha1(parent_id|squash(point).lower())[:12]``. A re-derived point
therefore collides with the locked copy even when the model hands it a new ``claim_id``,
which is what stops "verified twice with different wording" from slipping past L9.

Dedupe keeps the **earliest** instance: a later attempt can never replace a verified claim.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from typing import Final

from models import AtomicClaim

_WHITESPACE: Final = re.compile(r"\s+")


def squash(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def claim_fingerprint(claim: AtomicClaim) -> str:
    """``sha1(parent_id|squash(point).lower())[:12]`` — the cross-attempt dedupe key."""
    material = f"{claim.parent_id}|{squash(claim.point).lower()}"
    return hashlib.sha1(material.encode("utf-8")).hexdigest()[:12]


def dedupe_by_fingerprint(claims: Iterable[AtomicClaim]) -> list[AtomicClaim]:
    """Keep the earliest verified instance of each fingerprint, in input order."""
    seen: set[str] = set()
    kept: list[AtomicClaim] = []
    for claim in claims:
        fingerprint = claim_fingerprint(claim)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        kept.append(claim)
    return kept
