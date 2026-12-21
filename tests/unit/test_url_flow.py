"""One-command URL source flow: ingest --url, then refresh, then ask (spec.md §8.4)."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "url_flow.py"


def _load_flow() -> ModuleType:
    spec = importlib.util.spec_from_file_location("url_flow", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["url_flow"] = module
    spec.loader.exec_module(module)
    return module


flow = _load_flow()


def _fake_cli(
    calls: list[list[str]], *, fail_on: str | None = None
) -> Callable[[list[str]], int]:
    def fake(argv: list[str]) -> int:
        calls.append(argv)
        return 1 if argv[0] == fail_on else 0

    return fake


def test_flow_runs_ingest_refresh_and_ask_in_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(flow, "cli_main", _fake_cli(calls))

    code = flow.main(
        [
            "--url",
            "https://example.com/a",
            "--url",
            "https://example.com/b",
            "--query",
            "What is the retention period?",
            "--raw-dir",
            str(tmp_path),
            "--preset",
            "full",
        ]
    )

    assert code == 0
    assert calls == [
        [
            "ingest",
            str(tmp_path),
            "--preset",
            "full",
            "--url",
            "https://example.com/a",
            "--url",
            "https://example.com/b",
        ],
        ["refresh", str(tmp_path), "--preset", "full"],
        ["ask", "What is the retention period?", "--preset", "full"],
    ]


def test_flow_stops_at_the_first_failing_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(flow, "cli_main", _fake_cli(calls, fail_on="refresh"))

    code = flow.main(["--url", "https://example.com/a", "--query", "What changed?"])

    assert code == 1
    assert [call[0] for call in calls] == ["ingest", "refresh"]


def test_flow_defaults_to_lite_and_data_raw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(flow, "cli_main", _fake_cli(calls))

    assert flow.main(["--url", "https://example.com/a", "--query", "Q"]) == 0
    assert calls[0] == [
        "ingest",
        "data/raw",
        "--preset",
        "lite",
        "--url",
        "https://example.com/a",
    ]
    assert calls[1] == ["refresh", "data/raw", "--preset", "lite"]
    assert calls[2] == ["ask", "Q", "--preset", "lite"]
