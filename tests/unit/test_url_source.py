"""Ingest-time URL snapshot fetch (spec.md §8.4). No real network in tests."""

from __future__ import annotations

import hashlib
import json
from email.message import Message
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from errors import IngestionError
from ingestion import url_source
from ingestion.parser import parse_file
from ingestion.url_source import fetch_url, refresh_url_sources


class FakeHeaders:
    def __init__(
        self, charset: str | None, extra: dict[str, str] | None = None
    ) -> None:
        self._charset = charset
        self._extra = extra or {}

    def get_content_charset(self) -> str | None:
        return self._charset

    def get(self, name: str, default: str | None = None) -> str | None:
        return self._extra.get(name, default)


class FakeResponse:
    def __init__(
        self,
        body: bytes,
        *,
        url: str,
        charset: str | None = "utf-8",
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._body = body
        self._url = url
        self.status = status
        self.headers = FakeHeaders(charset, headers)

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


def _read_metadata(snapshot: Path) -> dict[str, object]:
    return json.loads(snapshot.with_suffix(".source.json").read_text(encoding="utf-8"))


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
    metadata = _read_metadata(snapshot)
    assert metadata["source_url"] == final
    assert metadata["requested_url"] == requested
    assert metadata["previous_source_urls"] == []
    assert metadata["http_status"] == 200
    assert metadata["content_sha256"] == hashlib.sha256(HTML.encode("utf-8")).hexdigest()
    assert metadata["fetched_at"].endswith("Z")
    assert metadata["etag"] is None
    assert metadata["last_modified"] is None
    assert metadata["removed"] is False
    assert metadata["unchanged"] is False
    assert metadata["content_changed"] is False
    assert metadata["previous_content_sha256"] is None
    assert parse_file(snapshot).source_url == final
    assert parse_file(snapshot).removed is False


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


def test_fetch_metadata_records_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        url_source,
        "urlopen",
        lambda *args, **kwargs: FakeResponse(
            HTML.encode("utf-8"),
            url="https://docs.example.com/retention",
            headers={
                "ETag": '"v1"',
                "Last-Modified": "Mon, 01 Dec 2026 10:00:00 GMT",
            },
        ),
    )

    snapshot = fetch_url("https://docs.example.com/retention", tmp_path)
    metadata = _read_metadata(snapshot)

    assert metadata["etag"] == '"v1"'
    assert metadata["last_modified"] == "Mon, 01 Dec 2026 10:00:00 GMT"


def test_refresh_sends_conditional_headers_and_304_keeps_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://docs.example.com/retention"
    requests: list[Request] = []

    def fake_urlopen(request: Request, timeout: float) -> FakeResponse:
        del timeout
        requests.append(request)
        if len(requests) == 1:
            return FakeResponse(
                HTML.encode("utf-8"),
                url=url,
                headers={
                    "ETag": '"v1"',
                    "Last-Modified": "Mon, 01 Dec 2026 10:00:00 GMT",
                },
            )
        headers = Message()
        headers["ETag"] = '"v2"'
        raise HTTPError(url, 304, "Not Modified", headers, None)

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    snapshot = fetch_url(url, tmp_path)
    before = _read_metadata(snapshot)
    snapshot_bytes = snapshot.read_bytes()

    assert fetch_url(url, tmp_path) == snapshot
    assert requests[0].get_header("If-none-match") is None
    assert requests[0].get_header("If-modified-since") is None
    assert requests[1].get_header("If-none-match") == '"v1"'
    assert (
        requests[1].get_header("If-modified-since")
        == "Mon, 01 Dec 2026 10:00:00 GMT"
    )
    assert snapshot.read_bytes() == snapshot_bytes
    metadata = _read_metadata(snapshot)
    assert metadata["http_status"] == 304
    assert metadata["unchanged"] is True
    assert metadata["removed"] is False
    assert metadata["content_sha256"] == before["content_sha256"]
    assert metadata["content_changed"] is False
    assert metadata["previous_content_sha256"] is None
    assert metadata["etag"] == '"v2"'
    assert metadata["last_modified"] == "Mon, 01 Dec 2026 10:00:00 GMT"
    assert parse_file(snapshot).unchanged is True


def test_304_without_a_snapshot_file_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://docs.example.com/retention"

    def not_modified(*args: object, **kwargs: object) -> FakeResponse:
        raise HTTPError(url, 304, "Not Modified", Message(), None)

    monkeypatch.setattr(url_source, "urlopen", not_modified)

    with pytest.raises(IngestionError, match="could not fetch"):
        fetch_url(url, tmp_path)
    assert not list(tmp_path.rglob("*.json"))


def test_refresh_detects_changed_and_unchanged_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = {"html": HTML}
    monkeypatch.setattr(
        url_source,
        "urlopen",
        lambda *args, **kwargs: FakeResponse(
            current["html"].encode("utf-8"), url="https://docs.example.com/retention"
        ),
    )
    url = "https://docs.example.com/retention"
    first = fetch_url(url, tmp_path)
    first_hash = _read_metadata(first)["content_sha256"]

    snapshot_bytes = first.read_bytes()
    fetch_url(url, tmp_path)
    same = _read_metadata(first)
    assert same["content_changed"] is False
    assert same["unchanged"] is True
    assert same["previous_content_sha256"] is None
    assert first.read_bytes() == snapshot_bytes

    changed_html = HTML.replace("21 days", "30 days")
    current["html"] = changed_html
    fetch_url(url, tmp_path)
    changed = _read_metadata(first)
    assert changed["content_changed"] is True
    assert changed["unchanged"] is False
    assert changed["previous_content_sha256"] == first_hash
    assert changed["content_sha256"] == hashlib.sha256(
        changed_html.encode("utf-8")
    ).hexdigest()

    current["html"] = HTML
    fetch_url(url, tmp_path)
    again = _read_metadata(first)
    assert again["content_changed"] is True
    assert again["unchanged"] is False
    assert again["previous_content_sha256"] == changed["content_sha256"]


@pytest.mark.parametrize("status", [404, 410])
def test_refresh_removed_page_writes_tombstone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    url = "https://docs.example.com/retention"
    monkeypatch.setattr(
        url_source,
        "urlopen",
        lambda *args, **kwargs: FakeResponse(HTML.encode("utf-8"), url=url),
    )
    snapshot = fetch_url(url, tmp_path)
    old_metadata = _read_metadata(snapshot)

    def gone(request: Request, timeout: float) -> FakeResponse:
        del request, timeout
        raise HTTPError(url, status, "Gone", Message(), None)

    monkeypatch.setattr(url_source, "urlopen", gone)
    assert fetch_url(url, tmp_path) == snapshot

    metadata = _read_metadata(snapshot)
    assert metadata["removed"] is True
    assert metadata["http_status"] == status
    assert metadata["content_sha256"] is None
    assert metadata["previous_content_sha256"] == old_metadata["content_sha256"]
    assert metadata["source_url"] == url
    assert metadata["requested_url"] == url
    # The old bytes stay on disk for audit; the parser marks the document removed.
    assert snapshot.read_text(encoding="utf-8") == HTML
    assert parse_file(snapshot).removed is True


def test_first_fetch_404_still_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://docs.example.com/missing"

    def gone(*args: object, **kwargs: object) -> FakeResponse:
        raise HTTPError(url, 404, "Not Found", Message(), None)

    monkeypatch.setattr(url_source, "urlopen", gone)

    with pytest.raises(IngestionError, match="could not fetch"):
        fetch_url(url, tmp_path)
    assert not list(tmp_path.rglob("*.json"))


def test_removed_refresh_without_snapshot_file_still_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://docs.example.com/retention"
    monkeypatch.setattr(
        url_source,
        "urlopen",
        lambda *args, **kwargs: FakeResponse(HTML.encode("utf-8"), url=url),
    )
    snapshot = fetch_url(url, tmp_path)
    sidecar = snapshot.with_suffix(".source.json")
    before = sidecar.read_text(encoding="utf-8")
    snapshot.unlink()

    def gone(request: Request, timeout: float) -> FakeResponse:
        del request, timeout
        raise HTTPError(url, 404, "Not Found", Message(), None)

    monkeypatch.setattr(url_source, "urlopen", gone)

    with pytest.raises(IngestionError, match="could not fetch"):
        fetch_url(url, tmp_path)
    assert not snapshot.exists()
    assert sidecar.read_text(encoding="utf-8") == before


def test_refresh_url_sources_reports_changed_unchanged_and_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed_url = "https://docs.example.com/changed"
    same_url = "https://docs.example.com/same"
    gone_url = "https://docs.example.com/gone"
    phase = {"refresh": False}

    def fake_urlopen(request: Request, timeout: float) -> FakeResponse:
        del timeout
        url = request.full_url
        if not phase["refresh"]:
            return FakeResponse(
                HTML.encode("utf-8"),
                url=url,
                headers={
                    "ETag": '"v1"',
                    "Last-Modified": "Mon, 01 Dec 2026 10:00:00 GMT",
                },
            )
        if url == changed_url:
            assert request.get_header("If-none-match") == '"v1"'
            return FakeResponse(
                HTML.replace("21 days", "30 days").encode("utf-8"),
                url=url,
                headers={"ETag": '"v2"'},
            )
        if url == same_url:
            assert request.get_header("If-none-match") == '"v1"'
            raise HTTPError(url, 304, "Not Modified", Message(), None)
        raise HTTPError(url, 404, "Not Found", Message(), None)

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    for url in (changed_url, same_url, gone_url):
        fetch_url(url, tmp_path)
    phase["refresh"] = True

    results = refresh_url_sources(tmp_path)

    assert {result.requested_url: result.status for result in results} == {
        changed_url: "changed",
        same_url: "unchanged",
        gone_url: "removed",
    }


def test_refresh_url_sources_without_stored_sources_returns_empty(
    tmp_path: Path,
) -> None:
    assert refresh_url_sources(tmp_path) == []


def test_refresh_url_sources_rejects_a_malformed_sidecar(tmp_path: Path) -> None:
    url_dir = tmp_path / "urls"
    url_dir.mkdir()
    (url_dir / "bad.source.json").write_text("not json", encoding="utf-8")

    with pytest.raises(IngestionError, match="cannot read source metadata"):
        refresh_url_sources(tmp_path)


def test_refetch_after_removal_clears_tombstone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://docs.example.com/retention"
    current: dict[str, object] = {"html": HTML}

    def serve(request: Request, timeout: float) -> FakeResponse:
        del request, timeout
        if current["html"] is None:
            raise HTTPError(url, 410, "Gone", Message(), None)
        return FakeResponse(str(current["html"]).encode("utf-8"), url=url)

    monkeypatch.setattr(url_source, "urlopen", serve)
    snapshot = fetch_url(url, tmp_path)
    current["html"] = None
    fetch_url(url, tmp_path)
    assert parse_file(snapshot).removed is True

    current["html"] = HTML.replace("21 days", "45 days")
    fetch_url(url, tmp_path)
    metadata = _read_metadata(snapshot)
    assert metadata["removed"] is False
    assert metadata["http_status"] == 200
    assert metadata["content_changed"] is True
    assert parse_file(snapshot).removed is False
