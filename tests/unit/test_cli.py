"""CLI wiring: ask builds the retriever and graph, then prints the assembled answer."""

from __future__ import annotations

import json
from typing import Any

import pytest

import cli
import graph.build
import retrieval.hybrid
from errors import IndexNotReady
from models import Telemetry, TraceEvent


class FakeGraph:
    def __init__(self, captured: dict[str, Any]) -> None:
        self._captured = captured

    def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        self._captured["state"] = state
        return {
            "final_answer": "Revenue grew 21 percent in 2021.",
            "exit_reason": "VERIFIED",
            "locked_claims": [],
            # Live objects, exactly as LangGraph hands them back.
            "telemetry": Telemetry(llm_calls=3),
            "trace": [
                TraceEvent(node="retrieve", action="retrieve", detail={"pass": 1})
            ],
        }


def patch_pipeline(
    monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any]
) -> None:
    monkeypatch.setattr(
        graph.build,
        "build_graph",
        lambda cfg, retriever: FakeGraph(captured),
    )
    monkeypatch.setattr(retrieval.hybrid, "build_retriever", lambda cfg: object())


def test_ask_runs_the_graph_and_prints_the_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, Any] = {}
    patch_pipeline(monkeypatch, captured)

    code = cli.main(["ask", "What was revenue growth in 2021?"])

    assert code == 0
    assert capsys.readouterr().out.strip() == "Revenue grew 21 percent in 2021."
    assert captured["state"]["query"] == "What was revenue growth in 2021?"
    assert captured["state"]["query_id"]


def test_ask_json_prints_the_state(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    patch_pipeline(monkeypatch, {})

    code = cli.main(["ask", "What was revenue growth?", "--json"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["final_answer"] == "Revenue grew 21 percent in 2021."
    assert payload["exit_reason"] == "VERIFIED"
    # The trace and telemetry must be JSON, not ``str(TraceEvent(...))``.
    assert payload["trace"] == [
        {
            "node": "retrieve",
            "action": "retrieve",
            "detail": {"pass": 1},
            "elapsed_ms": 0.0,
        }
    ]
    assert payload["telemetry"]["llm_calls"] == 3
    assert not any(isinstance(item, str) for item in payload["trace"])


def test_ask_reports_a_missing_index_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing(cfg: object) -> object:
        raise IndexNotReady("run pei-rag ingest")

    monkeypatch.setattr(retrieval.hybrid, "build_retriever", missing)

    assert cli.main(["ask", "anything"]) == 1
    assert "run pei-rag ingest" in capsys.readouterr().err
