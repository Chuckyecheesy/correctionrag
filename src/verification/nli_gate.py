"""Gate B — local NLI between the quote and the point (spec.md §11.3).

Premise is the verified quote, hypothesis is the claim's **point** (never the
interpretation: Gate C owns that and can read the whole chunk). The encoded pair must fit
the model window **before** the forward pass, or the claim fails
``NLI_INPUT_TOO_LONG`` — an over-long pair is unverifiable, not unentailed, and silently
truncating the premise is how a claim once got scored against text its quote never said.

Labels are resolved from ``config.id2label`` by case-insensitive substring, never by index:
the two checkpoints do not share an index order, and a revision may reorder them. A missing
label raises at load time; it never defaults to PASS.

Contradiction is checked before entailment: a claim can be both low-entailment and
high-contradiction, and contradiction is the more severe signal.

No ML import happens at module import: torch and transformers are loaded only when a real
classifier is constructed, so the contract suite (and CI) runs without them.
"""

from __future__ import annotations

import gc
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from config import AppConfig, load_preset
from errors import ModelLabelError
from models import AtomicClaim, GateBResult
from verification.nli_window import pair_fits_window

REQUIRED_LABELS: tuple[str, ...] = ("entailment", "neutral", "contradiction")

GateBCode = Literal["PASS", "NLI_NOT_ENTAILED", "NLI_CONTRADICTED", "NLI_INPUT_TOO_LONG"]


@dataclass(frozen=True)
class NliOutput:
    entailment: float
    neutral: float
    contradiction: float


def resolve_label_indices(id2label: Mapping[int, str]) -> dict[str, int]:
    """Map each required label to its index by substring, or raise ``ModelLabelError``."""
    by_name = {str(name).casefold(): int(index) for index, name in id2label.items()}
    resolved: dict[str, int] = {}
    for required in REQUIRED_LABELS:
        matches = sorted(index for name, index in by_name.items() if required in name)
        if not matches:
            raise ModelLabelError(f"no id2label entry contains {required!r}: {dict(id2label)}")
        resolved[required] = matches[0]
    if len(set(resolved.values())) != len(REQUIRED_LABELS):
        raise ModelLabelError(
            f"id2label does not give {REQUIRED_LABELS} distinct indices: {dict(id2label)}"
        )
    return resolved


def unpack_probabilities(
    probabilities: Sequence[float], indices: Mapping[str, int]
) -> NliOutput:
    """Read the three probabilities from their resolved positions."""
    return NliOutput(
        entailment=float(probabilities[indices["entailment"]]),
        neutral=float(probabilities[indices["neutral"]]),
        contradiction=float(probabilities[indices["contradiction"]]),
    )


class NliClassifier:
    """Transformers-backed scorer. Construct once per preset, never per request."""

    def __init__(self, tag: str, device: str, dtype: str, max_length: int = 512) -> None:
        # Imported here, not at module scope: the contract suite must not need torch.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tag = tag
        self.device = device
        self.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(tag)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                tag, torch_dtype=getattr(torch, dtype)
            )
            .to(device)
            .eval()
        )
        # Resolved from the model config, never hardcoded: the checkpoints disagree.
        self.indices = resolve_label_indices(self.model.config.id2label)

    def count_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[NliOutput]:
        import torch

        with torch.inference_mode():
            enc = self.tok(
                [premise for premise, _ in pairs],
                [hypothesis for _, hypothesis in pairs],
                truncation=False,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            probs = self.model(**enc).logits.softmax(dim=-1).float().cpu()
        return [unpack_probabilities(row.tolist(), self.indices) for row in probs]


def get_nli(cfg: AppConfig) -> NliClassifier:
    """Process-wide cached classifier for the configured preset (spec.md §3.3)."""
    return _load_nli(cfg.preset)


@lru_cache(maxsize=1)
def _load_nli(preset: str) -> NliClassifier:
    cfg = load_preset(preset)
    nli = cfg.models.nli
    return NliClassifier(nli.tag, cfg.runtime.device, cfg.runtime.dtype, nli.max_length)


def release_nli() -> None:
    """Drop the cached classifier; the next Gate B run reloads it.

    Gate B is the only phase that needs it, and the drafter that follows is the other 8B
    model. Keeping ~0.6 GB of torch resident while it generates is wasted RAM on the 8 GB
    CPU preset, so ``graph.build.release_torch_models`` releases the classifier before
    every draft (spec.md §3.3). Gate B reloads it on the next verification. A reload
    costs one cold start, not a second copy.
    """
    _load_nli.cache_clear()
    gc.collect()


def score_claims(claims: list[AtomicClaim], cfg: AppConfig) -> list[GateBResult]:
    """Score every claim, batched by ``models.nli.batch_size``, results in input order."""
    scorer = get_nli(cfg)
    results: dict[int, GateBResult] = {}
    fitting: list[int] = []

    for index, claim in enumerate(claims):
        fits = pair_fits_window(
            scorer.count_tokens(claim.quote),
            scorer.count_tokens(claim.point),
            scorer.max_length,
        )
        if fits:
            fitting.append(index)
        else:
            results[index] = _result(
                claim, NliOutput(0.0, 0.0, 0.0), "NLI_INPUT_TOO_LONG", scorer.tag
            )

    for offset in range(0, len(fitting), cfg.models.nli.batch_size):
        indices = fitting[offset : offset + cfg.models.nli.batch_size]
        outputs = scorer.score_batch([(claims[i].quote, claims[i].point) for i in indices])
        if len(outputs) != len(indices):
            raise ValueError(
                f"NLI returned {len(outputs)} scores for {len(indices)} pairs; "
                "results are positional and cannot be matched"
            )
        for index, output in zip(indices, outputs, strict=True):
            finite = _finite(output)
            results[index] = _result(claims[index], finite, _decide(finite, cfg), scorer.tag)

    # Indexing every position fails loudly if a claim ever escaped without a result.
    return [results[index] for index in range(len(claims))]


def _finite(output: NliOutput) -> NliOutput:
    """A non-finite probability is not evidence of entailment: fail the claim closed."""
    values = (output.entailment, output.neutral, output.contradiction)
    if not all(math.isfinite(value) for value in values):
        return NliOutput(0.0, 0.0, 0.0)
    return output


def _decide(output: NliOutput, cfg: AppConfig) -> GateBCode:
    if output.contradiction >= cfg.gates.nli_contradiction_max:
        return "NLI_CONTRADICTED"
    if output.entailment >= cfg.gates.nli_entailment_min:
        return "PASS"
    return "NLI_NOT_ENTAILED"


def _result(claim: AtomicClaim, output: NliOutput, code: GateBCode, tag: str) -> GateBResult:
    return GateBResult(
        claim_id=claim.claim_id,
        passed=code == "PASS",
        entailment=output.entailment,
        neutral=output.neutral,
        contradiction=output.contradiction,
        code=code,
        model_tag=tag,
    )
