"""End-to-end metrics for RAGTruth audits and answerable QA."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import benchmarks
import cli
from benchmarks.answer import build_answerer
from benchmarks.claims import claim_for, parent_for_context
from benchmarks.e2e import (
    AnswerabilityRecord,
    AnswerResult,
    AuditedClaim,
    RAGTruthE2ERecord,
    evaluate_answerability,
    evaluate_ragtruth_e2e,
    load_answerability,
    load_ragtruth_e2e,
)
from benchmarks.report import ANSWERABILITY_TARGETS, RAGTRUTH_E2E_TARGETS, assess_targets
from benchmarks.runner import run_eval
from config import load_preset
from errors import PeiRagError

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "answerability"
    / "questions.jsonl"
)


def test_e2e_api_is_public_and_sorted() -> None:
    for name in (
        "AnswerResult",
        "AnswerabilityMetrics",
        "AnswerabilityRecord",
        "Answerer",
        "AuditedClaim",
        "RAGTruthE2EMetrics",
        "RAGTruthE2ERecord",
        "build_answerer",
        "evaluate_answerability",
        "evaluate_ragtruth_e2e",
        "load_answerability",
        "load_ragtruth_e2e",
    ):
        assert hasattr(benchmarks, name), name
    assert sorted(benchmarks.__all__) == list(benchmarks.__all__)
    assert benchmarks.evaluate_ragtruth_e2e is evaluate_ragtruth_e2e
    assert benchmarks.evaluate_answerability is evaluate_answerability
    assert benchmarks.build_answerer is build_answerer


def test_ragtruth_end_to_end_scores_ucr_and_coverage() -> None:
    records = [
        RAGTruthE2ERecord(
            id="q1",
            context="Context one.",
            question="Question one?",
            claims=[
                AuditedClaim(text="Supported claim.", supported=True),
                AuditedClaim(text="Unsupported claim.", supported=False),
            ],
        ),
        RAGTruthE2ERecord(
            id="q2",
            context="Context two.",
            question="Question two?",
            claims=[],
        ),
        RAGTruthE2ERecord(
            id="q3",
            context="Context three.",
            question="Question three?",
            claims=[AuditedClaim(text="Another supported claim.", supported=True)],
        ),
    ]

    metrics = evaluate_ragtruth_e2e(records)

    assert metrics.questions == 3
    assert metrics.answered == 2
    assert metrics.claims == 3
    assert metrics.supported == 2
    assert metrics.unsupported == 1
    assert metrics.ucr == pytest.approx(1 / 3)
    assert metrics.coverage == pytest.approx(2 / 3)
    checks, blocked = assess_targets(metrics.as_dict(), RAGTRUTH_E2E_TARGETS)
    assert checks["ucr"]["blocked"] is True
    assert blocked is True


def test_ragtruth_end_to_end_all_refused_blocks_undefined_ucr() -> None:
    record = RAGTruthE2ERecord(
        id="q1",
        context="Context.",
        question="Question?",
        claims=[],
    )

    metrics = evaluate_ragtruth_e2e([record])

    assert metrics.ucr is None
    assert metrics.coverage == 0.0
    checks, blocked = assess_targets(metrics.as_dict(), RAGTRUTH_E2E_TARGETS)
    assert checks["ucr"]["blocked"] is True
    assert blocked is True


def test_ragtruth_end_to_end_loader_reports_line_and_validation_errors(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ragtruth_e2e.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "context": "Context.",
                        "question": "Question?",
                        "claims": [{"text": "Claim.", "supported": True}],
                    }
                ),
                json.dumps(
                    {
                        "id": "q2",
                        "context": "Context.",
                        "question": "Question?",
                        "claims": [{"text": "Missing audit label."}],
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        PeiRagError, match=r"ragtruth_e2e\.jsonl:2: invalid claims\.0\.supported"
    ):
        load_ragtruth_e2e(path)


def test_answerability_measures_coverage_over_refusal_and_expected_facts() -> None:
    records = [
        AnswerabilityRecord(
            id="r1",
            question="q1",
            expected_facts=["10-year frame warranty", "$35"],
        ),
        AnswerabilityRecord(
            id="r2",
            question="q2",
            expected_facts=["30 days"],
        ),
        AnswerabilityRecord(
            id="r3",
            question="q3",
            expected_facts=["2-year warranty"],
        ),
        AnswerabilityRecord(
            id="r4",
            question="q4",
            expected_facts=["2 business days", "$35"],
        ),
    ]
    answers = {
        "q1": AnswerResult(
            exit_reason="VERIFIED",
            claims=[
                "The bicycle has a 10-year frame warranty.",
                "Express shipping costs $35.",
            ],
        ),
        "q2": AnswerResult(exit_reason="VERIFICATION_FAILED", claims=[]),
        "q3": AnswerResult(
            exit_reason="VERIFIED",
            claims=["Battery pack is covered by a 2-year warranty."],
        ),
        "q4": AnswerResult(
            exit_reason="PARTIAL_VERIFIED",
            claims=["Express shipping takes 2 business days."],
        ),
    }

    metrics = evaluate_answerability(records, lambda question: answers[question])

    assert metrics.questions == 4
    assert metrics.answered == 3
    assert metrics.refused == 1
    assert metrics.coverage == pytest.approx(0.75)
    assert metrics.over_refusal == pytest.approx(0.25)
    assert metrics.expected_facts == 6
    assert metrics.expected_facts_matched == 4
    assert metrics.expected_fact_recall == pytest.approx(4 / 6)
    assert metrics.useful_answers == 2
    assert metrics.useful_answer_rate == pytest.approx(0.5)
    checks, blocked = assess_targets(metrics.as_dict(), ANSWERABILITY_TARGETS)
    assert checks["over_refusal"]["blocked"] is True
    assert blocked is True


def test_answerability_passes_when_all_questions_are_answered_with_facts() -> None:
    record = AnswerabilityRecord(
        id="r1", question="What is the return window?", expected_facts=["30 days"]
    )

    metrics = evaluate_answerability(
        [record],
        lambda question: AnswerResult(
            exit_reason="VERIFIED", claims=["Returns are accepted within 30 days."]
        ),
    )

    assert metrics.coverage == 1.0
    assert metrics.over_refusal == 0.0
    assert metrics.expected_fact_recall == 1.0
    assert metrics.useful_answer_rate == 1.0
    _, blocked = assess_targets(metrics.as_dict(), ANSWERABILITY_TARGETS)
    assert blocked is False


def test_answerability_tracks_unanswerable_refusal_separately() -> None:
    records = [
        AnswerabilityRecord(id="a1", question="qa1", expected_facts=["alpha"]),
        AnswerabilityRecord(id="a2", question="qa2", expected_facts=["beta"]),
        AnswerabilityRecord(id="u1", question="qu1", answerable=False),
        AnswerabilityRecord(id="u2", question="qu2", answerable=False),
    ]
    answers = {
        "qa1": AnswerResult(exit_reason="VERIFIED", claims=["Value alpha."]),
        "qa2": AnswerResult(exit_reason="VERIFICATION_FAILED", claims=[]),
        "qu1": AnswerResult(exit_reason="VERIFICATION_FAILED", claims=[]),
        "qu2": AnswerResult(exit_reason="VERIFIED", claims=["Unsupported answer."]),
    }

    metrics = evaluate_answerability(records, lambda question: answers[question])

    assert metrics.questions == 4
    assert metrics.answerable_questions == 2
    assert metrics.unanswerable_questions == 2
    assert metrics.answered == 2
    assert metrics.refused == 2
    assert metrics.coverage == pytest.approx(0.5)
    assert metrics.over_refusal == pytest.approx(0.5)
    assert metrics.unanswerable_refused == 1
    assert metrics.unanswerable_refusal_rate == pytest.approx(0.5)
    assert metrics.expected_facts == 2
    assert metrics.expected_facts_matched == 1
    assert metrics.expected_fact_recall == pytest.approx(0.5)
    assert metrics.useful_answers == 1
    assert metrics.useful_answer_rate == pytest.approx(0.5)


def test_answerability_record_requires_expected_facts_only_for_answerable() -> None:
    with pytest.raises(ValidationError, match="answerable question needs expected facts"):
        AnswerabilityRecord(id="a1", question="qa1")
    with pytest.raises(
        ValidationError, match="unanswerable question must not have expected facts"
    ):
        AnswerabilityRecord(
            id="u1", question="qu1", answerable=False, expected_facts=["alpha"]
        )

    record = AnswerabilityRecord(id="u1", question="qu1", answerable=False)
    assert record.answerable is False
    assert record.expected_facts == []


def test_answerability_loader_and_committed_fixture() -> None:
    records = load_answerability(FIXTURE)
    answerable = {record.id for record in records if record.answerable}
    unanswerable = {record.id for record in records if not record.answerable}

    assert len(records) == 15
    assert len(answerable) == 10
    assert len(unanswerable) == 5
    assert all(record.expected_facts for record in records if record.answerable)
    assert all(not record.expected_facts for record in records if not record.answerable)
    assert answerable == {
        "alder-frame-warranty",
        "alder-battery-warranty",
        "return-window",
        "standard-shipping",
        "express-shipping",
        "brake-check-interval",
        "warranty-repair-contact",
        "return-approval",
        "refund-timing",
        "same-day-dispatch",
    }
    assert unanswerable == {
        "tire-warranty",
        "restocking-fee",
        "canada-shipping-cost",
        "support-phone",
        "cash-on-delivery",
    }


def test_runner_scoring_for_audited_ragtruth_e2e(tmp_path: Path) -> None:
    path = tmp_path / "ragtruth_e2e.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"q{index}",
                    "context": "Context.",
                    "question": "Question?",
                    "claims": [{"text": "Supported claim.", "supported": True}],
                }
            )
            for index in range(2)
        ),
        encoding="utf-8",
    )

    report = run_eval("ragtruth_e2e", data=path, limit=1, seed=42)

    assert report["dataset"] == "ragtruth_e2e"
    assert report["questions"] == 1
    assert report["claims"] == 1
    assert report["ucr"] == 0.0
    assert report["coverage"] == 1.0
    assert report["hard_fail"] is False


def test_runner_answerability_uses_supplied_answerer_and_targets(
    tmp_path: Path,
) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(record)
            for record in [
                {
                    "id": "r1",
                    "question": "q1",
                    "expected_facts": ["alpha"],
                },
                {
                    "id": "r2",
                    "question": "q2",
                    "expected_facts": ["beta"],
                },
            ]
        ),
        encoding="utf-8",
    )

    report = run_eval(
        "answerability",
        data=path,
        answerer=lambda question: AnswerResult(
            exit_reason="VERIFIED",
            claims=["The answer includes alpha."] if question == "q1" else [],
        ),
    )

    assert report["dataset"] == "answerability"
    assert report["questions"] == 2
    assert report["answered"] == 1
    assert report["refused"] == 1
    assert report["coverage"] == 0.5
    assert report["over_refusal"] == 0.5
    assert report["expected_fact_recall"] == 0.5
    assert report["useful_answer_rate"] == 0.5
    assert report["hard_fail"] is True


def test_runner_answerability_reports_unanswerable_refusal_rate(
    tmp_path: Path,
) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(record)
            for record in [
                {"id": "a1", "question": "qa1", "expected_facts": ["alpha"]},
                {"id": "u1", "question": "qu1", "answerable": False},
            ]
        ),
        encoding="utf-8",
    )

    report = run_eval(
        "answerability",
        data=path,
        answerer=lambda question: AnswerResult(
            exit_reason="VERIFIED" if question == "qa1" else "VERIFICATION_FAILED",
            claims=["The answer includes alpha."] if question == "qa1" else [],
        ),
    )

    assert report["answerable_questions"] == 1
    assert report["unanswerable_questions"] == 1
    assert report["coverage"] == 1.0
    assert report["over_refusal"] == 0.0
    assert report["unanswerable_refused"] == 1
    assert report["unanswerable_refusal_rate"] == 1.0
    assert report["hard_fail"] is False


def test_runner_answerability_fixture_requires_real_answerer_when_not_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "benchmarks.runner.build_answerer",
        lambda cfg: lambda question: AnswerResult(
            exit_reason="VERIFIED", claims=["10-year frame warranty"]
        ),
    )

    report = run_eval("answerability")

    assert report["dataset"] == "answerability"
    assert report["questions"] == len(load_answerability(FIXTURE))
    assert report["answerable_questions"] == 10
    assert report["unanswerable_questions"] == 5
    assert report["coverage"] == 1.0
    assert report["over_refusal"] == 0.0
    assert report["hard_fail"] is False


def test_cli_accepts_new_eval_datasets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str] = []

    def fake_run_eval(dataset: str, **kwargs: object) -> dict[str, object]:
        seen.append(dataset)
        return {"dataset": dataset, "checks": {}, "hard_fail": False}

    monkeypatch.setattr(benchmarks, "run_eval", fake_run_eval)
    assert cli.main(["eval", "--dataset", "ragtruth_e2e"]) == 0
    assert cli.main(["eval", "--dataset", "answerability"]) == 0
    capsys.readouterr()
    assert seen == ["ragtruth_e2e", "answerability"]


def test_build_answerer_runs_graph_and_maps_locked_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import graph.build
    import retrieval.hybrid

    context = "The Alder City commuter bicycle includes a 10-year frame warranty."
    parent = parent_for_context(context)
    claim = claim_for(
        "The Alder City commuter bicycle includes a 10-year frame warranty.",
        context,
        parent.parent_id,
    )
    assert claim is not None

    class FakeGraph:
        def invoke(self, state: dict[str, object]) -> dict[str, object]:
            assert state["query"] == "Frame warranty?"
            return {
                "exit_reason": "VERIFIED",
                "locked_claims": [claim],
                "final_answer": "A verified answer.",
            }

    monkeypatch.setattr(
        graph.build, "build_graph", lambda cfg, retriever: FakeGraph()
    )
    monkeypatch.setattr(
        retrieval.hybrid, "build_retriever", lambda cfg: object()
    )

    result = build_answerer(load_preset("lite"))("Frame warranty?")

    assert result.exit_reason == "VERIFIED"
    assert result.claims == [f"{claim.point} {claim.interpretation}"]
