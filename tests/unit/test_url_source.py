"""Ingest-time URL snapshot fetch (spec.md §8.4). No real network in tests."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request

import pytest

from errors import IngestionError
from ingestion import url_source
from ingestion.parser import parse_file
from ingestion.url_source import fetch_url


class FakeHeaders:
    def __init__(self, charset: str | None) -> None:
        self._charset = charset

    def get_content_charset(self) -> str | None:
        return self._charset


class FakeResponse:
    def __init__(
        self,
        body: bytes,
        *,
        url: str,
        charset: str | None = "utf-8",
    ) -> None:
        self._body = body
        self._url = url
        self.headers = FakeHeaders(charset)

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


HTML = (
    "<html><body><h1>Retention Policy</h1>"
    "<p>Deleted records remain recoverable for 21 days before permanent removal.</p>"
    "</body></html>"
)


def test_fetch_url_saves_snapshot_and_source_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested = "http://docs.example.com/retention"
    final = "https://docs.example.com/retention"
    calls: list[tuple[str, float]] = []

    def fake_urlopen(request: Request, timeout: float) -> FakeResponse:
        calls.append((request.full_url, timeout))
        return FakeResponse(HTML.encode("utf-8"), url=final)

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)

    snapshot = fetch_url(requested, tmp_path)

    assert calls == [(requested, url_source.URL_TIMEOUT_S)]
    assert snapshot.parent == tmp_path / "urls"
    assert snapshot.suffix == ".html"
    assert snapshot.read_text(encoding="utf-8") == HTML
    sidecar = snapshot.with_suffix(".source.json")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    assert metadata["source_url"] == final
    assert metadata["requested_url"] == requested
    assert metadata["previous_source_urls"] == []
    assert parse_file(snapshot).source_url == final


def test_non_http_urls_are_rejected_without_fetching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[int] = []
    monkeypatch.setattr(
        url_source, "urlopen", lambda *args, **kwargs: called.append(1)
    )

    with pytest.raises(IngestionError, match="only http/https"):
        fetch_url("file:///etc/passwd", tmp_path)

    assert called == []


def test_oversized_page_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(url_source, "MAX_URL_BYTES", 16)
    monkeypatch.setattr(
        url_source,
        "urlopen",
        lambda *args, **kwargs: FakeResponse(b"x" * 17, url="https://example.com/"),
    )

    with pytest.raises(IngestionError, match="byte limit"):
        fetch_url("https://example.com/", tmp_path)

    assert not list(tmp_path.rglob("*.html"))


def test_fetch_failure_wraps_as_ingestion_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> FakeResponse:
        raise URLError("offline")

    monkeypatch.setattr(url_source, "urlopen", fail)

    with pytest.raises(IngestionError, match="could not fetch"):
        fetch_url("https://example.com/", tmp_path)
