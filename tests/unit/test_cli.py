"""CLI wiring: ask builds the retriever and graph, then prints the assembled answer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import cli
import graph.build
import retrieval.hybrid
from errors import IndexNotReady, IngestionError
from ingestion.records import IngestStats
from ingestion.url_source import UrlRefreshResult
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


def test_ingest_url_fetches_snapshot_then_ingests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, Any] = {}

    def fake_fetch(url: str, raw_dir: Path) -> Path:
        captured["fetch"] = (url, raw_dir)
        return raw_dir / "urls" / "snapshot.html"

    def fake_ingest(raw_dir: Path, cfg: object, **kwargs: object) -> IngestStats:
        del cfg, kwargs
        captured["raw_dir"] = raw_dir
        return IngestStats(documents=1, parents=1, children=1)

    monkeypatch.setattr(cli, "fetch_url", fake_fetch)
    monkeypatch.setattr(cli, "ingest_directory", fake_ingest)

    code = cli.main(["ingest", str(tmp_path), "--url", "https://example.com/policy"])

    assert code == 0
    assert captured["fetch"] == ("https://example.com/policy", tmp_path)
    assert captured["raw_dir"] == tmp_path
    assert "ingested 1 document(s)" in capsys.readouterr().out


def test_ingest_url_alone_uses_the_default_raw_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_fetch(url: str, raw_dir: Path) -> Path:
        captured["fetch"] = (url, raw_dir)
        return raw_dir / "urls" / "snapshot.html"

    def fake_ingest(raw_dir: Path, cfg: object, **kwargs: object) -> IngestStats:
        del cfg, kwargs
        captured["raw_dir"] = raw_dir
        return IngestStats(documents=1, parents=1, children=1)

    monkeypatch.setattr(cli, "fetch_url", fake_fetch)
    monkeypatch.setattr(cli, "ingest_directory", fake_ingest)

    code = cli.main(["ingest", "--url", "https://example.com/policy"])

    assert code == 0
    assert captured["fetch"] == ("https://example.com/policy", Path("data/raw"))
    assert captured["raw_dir"] == Path("data/raw")


def test_refresh_reports_each_url_and_ingests_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, Any] = {}
    results = [
        UrlRefreshResult("https://example.com/a", "changed"),
        UrlRefreshResult("https://example.com/b", "unchanged"),
        UrlRefreshResult("https://example.com/c", "removed"),
    ]

    def fake_refresh(raw_dir: Path) -> list[UrlRefreshResult]:
        captured["raw_dir"] = raw_dir
        return results

    def fake_ingest(raw_dir: Path, cfg: object, **kwargs: object) -> IngestStats:
        del cfg
        captured["ingest"] = raw_dir
        captured["ingest_kwargs"] = kwargs
        return IngestStats(documents=1, parents=2, children=3)

    monkeypatch.setattr(cli, "refresh_url_sources", fake_refresh)
    monkeypatch.setattr(cli, "ingest_directory", fake_ingest)

    code = cli.main(["refresh", str(tmp_path)])

    assert code == 0
    assert captured["raw_dir"] == tmp_path
    assert captured["ingest"] == tmp_path
    assert captured["ingest_kwargs"]["skip_unchanged_local"] is True
    out = capsys.readouterr().out
    assert "changed: https://example.com/a" in out
    assert "unchanged: https://example.com/b" in out
    assert "removed: https://example.com/c" in out
    assert "checked 3 URL source(s): 1 changed, 1 unchanged, 1 removed" in out
    assert "ingested 1 document(s): 2 parents, 3 children" in out


def test_refresh_without_stored_url_sources_does_not_ingest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    called: list[int] = []
    monkeypatch.setattr(cli, "refresh_url_sources", lambda raw_dir: [])
    monkeypatch.setattr(
        cli, "ingest_directory", lambda *args, **kwargs: called.append(1)
    )

    code = cli.main(["refresh", str(tmp_path)])

    assert code == 0
    assert called == []
    assert "no stored URL sources" in capsys.readouterr().out


def test_refresh_defaults_to_data_raw(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, Path] = {}

    def fake_refresh(raw_dir: Path) -> list[UrlRefreshResult]:
        captured["raw_dir"] = raw_dir
        return []

    monkeypatch.setattr(cli, "refresh_url_sources", fake_refresh)

    assert cli.main(["refresh"]) == 0
    assert captured["raw_dir"] == Path("data/raw")
    assert "no stored URL sources" in capsys.readouterr().out


def test_refresh_reports_a_fetch_failure_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(raw_dir: Path) -> list[UrlRefreshResult]:
        del raw_dir
        raise IngestionError("could not fetch source URL")

    monkeypatch.setattr(cli, "refresh_url_sources", fail)

    assert cli.main(["refresh", str(tmp_path)]) == 1
    assert "could not fetch source URL" in capsys.readouterr().err


def test_ingest_without_a_dir_or_url_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["ingest"])

    assert exc.value.code == 2


def test_eval_prints_metrics_and_exits_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import benchmarks.runner

    captured: dict[str, Any] = {}

    def fake_run_eval(dataset: str, **kwargs: Any) -> dict[str, Any]:
        captured["dataset"] = dataset
        captured["kwargs"] = kwargs
        return {
            "dataset": dataset,
            "gate_a_p99_ms": 1.5,
            "checks": {},
            "hard_fail": False,
        }

    monkeypatch.setattr(benchmarks.runner, "run_eval", fake_run_eval)

    code = cli.main(
        ["eval", "--dataset", "latency", "--limit", "5", "--seed", "7"]
    )

    assert code == 0
    assert captured["dataset"] == "latency"
    assert captured["kwargs"]["limit"] == 5
    assert captured["kwargs"]["seed"] == 7
    out = capsys.readouterr().out
    assert "gate_a_p99_ms: 1.5000" in out
    assert "hard_fail: false" in out


def test_eval_json_hard_fail_exits_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import benchmarks.runner

    monkeypatch.setattr(
        benchmarks.runner,
        "run_eval",
        lambda dataset, **kwargs: {
            "dataset": dataset,
            "checks": {"kappa": {"blocked": True}},
            "hard_fail": True,
        },
    )

    code = cli.main(["eval", "--dataset", "faithbench", "--json"])

    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["hard_fail"] is True


def test_eval_reports_dataset_error_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import benchmarks.runner

    def fail(dataset: str, **kwargs: Any) -> dict[str, Any]:
        del dataset, kwargs
        raise IngestionError("benchmark dataset not found: data/benchmarks/x.jsonl")

    monkeypatch.setattr(benchmarks.runner, "run_eval", fail)

    assert cli.main(["eval", "--dataset", "ragtruth"]) == 1
    assert "benchmark dataset not found" in capsys.readouterr().err
