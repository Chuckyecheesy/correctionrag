"""Gate B decides on probabilities, never on labels by index (spec.md §11.3).

No transformers, no torch: the cached scorer is replaced with a fake that returns injected
probabilities, which is exactly what the gate is allowed to depend on.
"""

from __future__ import annotations

import pytest

from config import AppConfig, load_preset
from errors import ModelLabelError
from models import AtomicClaim, GateBResult
from verification import nli_gate
from verification.nli_gate import (
    NliOutput,
    resolve_label_indices,
    score_claims,
    unpack_probabilities,
)

QUOTE = "Revenue grew 21% in 2021 across every region."
POINT = "Revenue grew 21% in 2021."


class FakeNli:
    tag = "fake-nli"

    def __init__(
        self,
        output: NliOutput | None = None,
        *,
        tokens: int | None = None,
        max_length: int = 512,
    ) -> None:
        self.output = output or NliOutput(0.9, 0.09, 0.01)
        self.tokens = tokens
        self.max_length = max_length
        self.calls: list[list[tuple[str, str]]] = []

    def count_tokens(self, text: str) -> int:
        return self.tokens if self.tokens is not None else len(text)

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[NliOutput]:
        self.calls.append(list(pairs))
        return [self.output for _ in pairs]


@pytest.fixture
def cfg() -> AppConfig:
    return load_preset("lite")


def run_gate(
    monkeypatch: pytest.MonkeyPatch, cfg: AppConfig, claims: list[AtomicClaim], fake: FakeNli
) -> list[GateBResult]:
    monkeypatch.setattr(nli_gate, "get_nli", lambda _cfg: fake)
    return score_claims(claims, cfg)


def make_claim(claim_id: str = "c01", point: str = POINT, quote: str = QUOTE) -> AtomicClaim:
    return AtomicClaim.model_validate(
        {
            "claim_id": claim_id,
            "point": point,
            "evidence": [{"parent_id": "p_000000000001", "exact_quote": quote}],
            "interpretation": "Revenue rose across the region last year.",
        }
    )


# ------------------------------------------------------------------------------ B3


def test_b3_contradiction_is_checked_before_entailment(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A high-entailment, contradicting pair is a contradiction, not a near miss."""
    fake = FakeNli(NliOutput(entailment=0.99, neutral=0.0, contradiction=0.06))

    (result,) = run_gate(monkeypatch, cfg, [make_claim()], fake)

    assert result.code == "NLI_CONTRADICTED"
    assert result.passed is False


# ------------------------------------------------------------------------------ B4


@pytest.mark.parametrize(
    ("entailment", "contradiction", "code"),
    [
        (0.85, 0.0, "PASS"),  # the boundary is inclusive on entailment
        (0.8499, 0.0, "NLI_NOT_ENTAILED"),
        (0.99, 0.0499, "PASS"),  # the boundary is exclusive on contradiction
        (0.99, 0.05, "NLI_CONTRADICTED"),
        (0.99, 0.0501, "NLI_CONTRADICTED"),
        (0.0, 1.0, "NLI_CONTRADICTED"),
    ],
)
def test_b4_threshold_boundaries_are_exact(
    cfg: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    entailment: float,
    contradiction: float,
    code: str,
) -> None:
    fake = FakeNli(NliOutput(entailment, 0.0, contradiction))

    (result,) = run_gate(monkeypatch, cfg, [make_claim()], fake)

    assert result.code == code
    assert result.passed is (code == "PASS")
    assert (result.entailment, result.contradiction) == (entailment, contradiction)


def test_nan_probability_fails_closed(cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeNli(NliOutput(float("nan"), 0.0, 0.0))

    (result,) = run_gate(monkeypatch, cfg, [make_claim()], fake)

    assert result.code == "NLI_NOT_ENTAILED"


# ------------------------------------------------------------------------------ B5


def test_b5_shuffled_id2label_is_resolved_by_name() -> None:
    """Index 2 is entailment here; reading position 0 as entailment would invert the gate."""
    indices = resolve_label_indices({0: "neutral", 1: "contradiction", 2: "entailment"})

    assert indices == {"entailment": 2, "neutral": 0, "contradiction": 1}
    output = unpack_probabilities([0.1, 0.2, 0.7], indices)
    assert (output.entailment, output.neutral, output.contradiction) == (0.7, 0.1, 0.2)


def test_b5_missing_label_raises_instead_of_defaulting() -> None:
    with pytest.raises(ModelLabelError, match="entailment"):
        resolve_label_indices({0: "neutral", 1: "contradiction"})


def test_b5_uninformative_labels_raise() -> None:
    with pytest.raises(ModelLabelError, match="entailment"):
        resolve_label_indices({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})


# --------------------------------------------------------------------- window/batching


def test_over_window_pair_never_reaches_the_model(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """600 + 600 + 3 specials exceeds 512; the claim fails before any forward pass."""
    fake = FakeNli(tokens=600)

    (result,) = run_gate(monkeypatch, cfg, [make_claim()], fake)

    assert result.code == "NLI_INPUT_TOO_LONG"
    assert result.passed is False
    assert fake.calls == []


def test_over_window_claim_does_not_shift_its_siblings_results(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Results are positional: skipping the long claim must not move the short one."""
    fake = FakeNli()

    results = run_gate(
        monkeypatch,
        cfg,
        [make_claim("c01"), make_claim("c02", quote="x" * 600)],
        fake,
    )

    assert [result.claim_id for result in results] == ["c01", "c02"]
    assert [result.code for result in results] == ["PASS", "NLI_INPUT_TOO_LONG"]
    assert len(fake.calls) == 1
    assert fake.calls[0] == [(QUOTE, POINT)]


def test_claims_are_scored_in_one_batched_call(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeNli()

    results = run_gate(monkeypatch, cfg, [make_claim("c01"), make_claim("c02")], fake)

    assert len(fake.calls) == 1
    assert fake.calls[0] == [(QUOTE, POINT), (QUOTE, POINT)]
    assert [result.claim_id for result in results] == ["c01", "c02"]
    assert all(result.passed for result in results)


def test_release_drops_the_classifier_and_the_next_verification_reloads_it(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate B owns the NLI only for its batch; the cache is cleared between phases."""
    built: list[str] = []

    class CountingNli(FakeNli):
        def __init__(
            self, tag: str, device: str, dtype: str, max_length: int = 512
        ) -> None:
            del device, dtype
            built.append(tag)
            super().__init__(max_length=max_length)

    monkeypatch.setattr(nli_gate, "NliClassifier", CountingNli)
    nli_gate.release_nli()

    first = nli_gate.get_nli(cfg)

    assert nli_gate.get_nli(cfg) is first
    assert built == [cfg.models.nli.tag]

    nli_gate.release_nli()

    assert nli_gate.get_nli(cfg) is not first
    assert built == [cfg.models.nli.tag, cfg.models.nli.tag]
    nli_gate.release_nli()


def test_batches_respect_the_configured_batch_size(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    claims = [make_claim(f"c{index:02d}") for index in range(1, 18)]
    fake = FakeNli()

    results = run_gate(monkeypatch, cfg, claims, fake)

    batch_size = cfg.models.nli.batch_size
    assert batch_size == 16
    assert [len(call) for call in fake.calls] == [batch_size, 1]
    assert len(results) == len(claims)
