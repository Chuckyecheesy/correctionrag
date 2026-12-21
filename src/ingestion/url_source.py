"""Fetch a web page into a local snapshot at ingest time (spec.md §8.4).

The request path never calls this module: `pei-rag ask` is served only from the stored
corpus. A snapshot is saved under `<raw_dir>/urls/` as HTML plus a `.source.json` sidecar
holding the page's final http(s) URL and fetch metadata (fetch time, content sha256, HTTP
status, ETag, Last-Modified). The sidecar is what makes the Sources link and drift state
survive a later `pei-rag ingest ./data/raw` without network access.

On refresh, a changed content hash sets `content_changed` and records the previous hash.
A refresh sends the stored ETag and Last-Modified as conditional headers. A 304 Not
Modified, or a 200 with unchanged bytes and the same final URL, marks the sidecar
`unchanged: true`; ingestion then keeps the existing chunks without re-embedding. A 404
or 410 for an existing snapshot writes a removal tombstone (`removed: true`) and keeps the
old snapshot bytes for audit; ingestion then deletes that source's stale chunks.

Only http and https URLs are accepted. The body is capped so a huge or streaming response
cannot exhaust memory, and every fetch/decode failure becomes `IngestionError`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from errors import IngestionError
from ingestion.parser import (
    SOURCE_SIDECAR_SUFFIX,
    source_metadata_for,
    source_sidecar_for,
)

MAX_URL_BYTES = 5 * 1024 * 1024
URL_TIMEOUT_S = 30.0
USER_AGENT = "pei-rag/0.1 (+https://github.com/Chuckyecheesy/correctionrag)"
URL_SNAPSHOT_DIR = "urls"
REMOVED_STATUS_CODES = frozenset({404, 410})
NOT_MODIFIED_STATUS_CODE = 304

_SAFE_HOST_RE = re.compile(r"[^a-z0-9.-]+")


def validate_source_url(url: str) -> str:
    """Return the stripped URL, or raise when it is not an http(s) URL with a host."""
    cleaned = url.strip()
    parts = urlsplit(cleaned)
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        raise IngestionError(f"unsupported source URL (only http/https): {url!r}")
    return cleaned


def snapshot_path_for(url: str, raw_dir: Path) -> Path:
    """Deterministic snapshot path for a URL, so re-fetching overwrites the same file."""
    parts = urlsplit(url)
    host = _SAFE_HOST_RE.sub("-", (parts.hostname or "page").lower()).strip("-") or "page"
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    return raw_dir / URL_SNAPSHOT_DIR / f"{host[:60]}_{digest}.html"


def _decode(body: bytes, charset: str | None) -> str:
    encoding = charset or "utf-8"
    try:
        return body.decode(encoding, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def _now_iso() -> str:
    return (
        datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_sidecar(sidecar: Path) -> dict[str, Any] | None:
    if not sidecar.is_file():
        return None
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _sidecar_urls(payload: dict[str, Any]) -> list[str]:
    """Valid http(s) URLs recorded in a sidecar (current target plus old targets)."""
    found: list[object] = []
    previous = payload.get("previous_source_urls")
    if isinstance(previous, list):
        found.extend(previous)
    found.append(payload.get("source_url"))
    urls: list[str] = []
    for item in found:
        if not isinstance(item, str):
            continue
        try:
            cleaned = validate_source_url(item)
        except IngestionError:
            continue
        if cleaned not in urls:
            urls.append(cleaned)
    return urls


def _previous_source_urls(old: dict[str, Any], source_url: str) -> list[str]:
    """Old redirect targets carried forward, excluding the new target."""
    return [url for url in _sidecar_urls(old) if url != source_url]


def _old_content_sha256(snapshot: Path, old: dict[str, Any]) -> str | None:
    """Hash of the snapshot bytes being replaced, from disk or the old sidecar."""
    if snapshot.is_file():
        try:
            return hashlib.sha256(snapshot.read_bytes()).hexdigest()
        except OSError:
            pass
    stored = old.get("content_sha256")
    return stored if isinstance(stored, str) and stored else None


def _stored_str(old: dict[str, Any], key: str) -> str | None:
    value = old.get(key)
    return value if isinstance(value, str) and value.strip() else None


def _stored_source_url(old: dict[str, Any], default: str) -> str:
    stored = old.get("source_url")
    if isinstance(stored, str):
        with contextlib.suppress(IngestionError):
            return validate_source_url(stored)
    return default


def _conditional_headers(snapshot: Path, old: dict[str, Any]) -> dict[str, str]:
    """Conditional request headers for an existing, live snapshot."""
    if not snapshot.is_file() or old.get("removed") is True:
        return {}
    headers: dict[str, str] = {}
    etag = _stored_str(old, "etag")
    last_modified = _stored_str(old, "last_modified")
    if etag is not None:
        headers["If-None-Match"] = etag
    if last_modified is not None:
        headers["If-Modified-Since"] = last_modified
    return headers


def _response_header(response: object, name: str) -> str | None:
    headers = getattr(response, "headers", None)
    getter = getattr(headers, "get", None)
    value = getter(name) if callable(getter) else None
    return value if isinstance(value, str) and value.strip() else None


def _response_status(response: object) -> int:
    status = getattr(response, "status", None)
    return status if isinstance(status, int) else 200


def _write_sidecar(sidecar: Path, payload: dict[str, Any]) -> None:
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_fetch_sidecar(
    snapshot: Path,
    *,
    requested_url: str,
    source_url: str,
    old: dict[str, Any],
    status: int,
    etag: str | None,
    last_modified: str | None,
    content_sha256: str | None,
    removed: bool = False,
    unchanged: bool = False,
    content_changed: bool = False,
    previous_content_sha256: str | None = None,
) -> None:
    """Write one snapshot sidecar with the shared fetch-metadata shape."""
    _write_sidecar(
        source_sidecar_for(snapshot),
        {
            "source_url": source_url,
            "requested_url": requested_url,
            "previous_source_urls": _previous_source_urls(old, source_url),
            "fetched_at": _now_iso(),
            "content_sha256": content_sha256,
            "http_status": status,
            "etag": etag,
            "last_modified": last_modified,
            "removed": removed,
            "unchanged": unchanged,
            "content_changed": content_changed,
            "previous_content_sha256": previous_content_sha256,
        },
    )


def _record_removed(
    url: str,
    raw_dir: Path,
    *,
    status: int,
    etag: str | None,
    last_modified: str | None,
) -> Path | None:
    """Mark an existing snapshot as removed after a 404/410 refresh, else return None."""
    snapshot = snapshot_path_for(url, raw_dir)
    if not snapshot.is_file():
        return None
    old = _read_sidecar(source_sidecar_for(snapshot)) or {}
    _write_fetch_sidecar(
        snapshot,
        requested_url=url,
        source_url=_stored_source_url(old, url),
        old=old,
        status=status,
        etag=etag,
        last_modified=last_modified,
        content_sha256=None,
        removed=True,
        previous_content_sha256=_old_content_sha256(snapshot, old),
    )
    return snapshot


def _record_not_modified(
    url: str,
    raw_dir: Path,
    *,
    etag: str | None,
    last_modified: str | None,
) -> Path | None:
    """Keep an existing live snapshot after a 304 refresh, else return None."""
    snapshot = snapshot_path_for(url, raw_dir)
    if not snapshot.is_file():
        return None
    old = _read_sidecar(source_sidecar_for(snapshot)) or {}
    if old.get("removed") is True:
        return None
    content_sha256 = _old_content_sha256(snapshot, old)
    if content_sha256 is None:
        return None
    _write_fetch_sidecar(
        snapshot,
        requested_url=url,
        source_url=_stored_source_url(old, url),
        old=old,
        status=NOT_MODIFIED_STATUS_CODE,
        etag=etag if etag is not None else _stored_str(old, "etag"),
        last_modified=(
            last_modified
            if last_modified is not None
            else _stored_str(old, "last_modified")
        ),
        content_sha256=content_sha256,
        unchanged=True,
    )
    return snapshot


def fetch_url(url: str, raw_dir: Path, *, timeout_s: float = URL_TIMEOUT_S) -> Path:
    """Fetch one HTML page and store its snapshot plus source-URL sidecar.

    The snapshot is parsed by the normal ingestion pipeline; its text is the only evidence
    later gates can quote. A 404/410 for an existing snapshot writes a removal tombstone
    instead of raising, so ingestion can delete that source's stale chunks.
    """
    url = validate_source_url(url)
    snapshot = snapshot_path_for(url, raw_dir)
    sidecar = source_sidecar_for(snapshot)
    old = _read_sidecar(sidecar) or {}
    request = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
            **_conditional_headers(snapshot, old),
        },
    )
    try:
        with urlopen(request, timeout=timeout_s) as response:
            body = response.read(MAX_URL_BYTES + 1)
            final_url = response.geturl()
            charset = response.headers.get_content_charset()
            status = _response_status(response)
            etag = _response_header(response, "ETag")
            last_modified = _response_header(response, "Last-Modified")
    except HTTPError as exc:
        if exc.code in REMOVED_STATUS_CODES:
            removed = _record_removed(
                url,
                raw_dir,
                status=exc.code,
                etag=_response_header(exc, "ETag"),
                last_modified=_response_header(exc, "Last-Modified"),
            )
            if removed is not None:
                return removed
        if exc.code == NOT_MODIFIED_STATUS_CODE:
            kept = _record_not_modified(
                url,
                raw_dir,
                etag=_response_header(exc, "ETag"),
                last_modified=_response_header(exc, "Last-Modified"),
            )
            if kept is not None:
                return kept
        raise IngestionError(f"could not fetch source URL {url}: {exc}") from exc
    except (URLError, OSError, ValueError) as exc:
        raise IngestionError(f"could not fetch source URL {url}: {exc}") from exc
    if len(body) > MAX_URL_BYTES:
        raise IngestionError(
            f"source URL exceeds the {MAX_URL_BYTES}-byte limit: {url}"
        )
    final_url = validate_source_url(final_url)
    text = _decode(body, charset)
    content_sha256 = _sha256_text(text)

    old_hash = _old_content_sha256(snapshot, old)
    old_source = _stored_source_url(old, final_url)
    unchanged = (
        snapshot.is_file()
        and old.get("removed") is not True
        and old_source == final_url
        and old_hash is not None
        and old_hash == content_sha256
    )
    content_changed = old_hash is not None and old_hash != content_sha256
    if not unchanged:
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(text, encoding="utf-8")
    _write_fetch_sidecar(
        snapshot,
        requested_url=url,
        source_url=final_url,
        old=old,
        status=status,
        etag=etag,
        last_modified=last_modified,
        content_sha256=content_sha256,
        unchanged=unchanged,
        content_changed=content_changed,
        previous_content_sha256=old_hash if content_changed else None,
    )
    return snapshot


@dataclass(frozen=True)
class UrlRefreshResult:
    """One stored URL source's outcome after a conditional refresh."""

    requested_url: str
    status: Literal["changed", "unchanged", "removed"]


def stored_source_urls(raw_dir: Path) -> list[str]:
    """Requested URLs of saved URL snapshots below ``raw_dir``/urls."""
    url_dir = raw_dir.resolve() / URL_SNAPSHOT_DIR
    if not url_dir.is_dir():
        return []
    urls: list[str] = []
    for sidecar in sorted(url_dir.glob(f"*{SOURCE_SIDECAR_SUFFIX}")):
        _, requested_url, _, _, _ = source_metadata_for(sidecar)
        if requested_url is not None and requested_url not in urls:
            urls.append(requested_url)
    return urls


def refresh_url_sources(raw_dir: Path) -> list[UrlRefreshResult]:
    """Refresh every stored URL source with conditional requests and classify it.

    Unchanged pages keep their snapshot and are skipped by ingestion; removed pages
    write a tombstone; every other result needs ingestion.
    """
    results: list[UrlRefreshResult] = []
    for url in stored_source_urls(raw_dir):
        snapshot = fetch_url(url, raw_dir)
        _, _, _, removed, unchanged = source_metadata_for(
            source_sidecar_for(snapshot)
        )
        status: Literal["changed", "unchanged", "removed"]
        if removed:
            status = "removed"
        elif unchanged:
            status = "unchanged"
        else:
            status = "changed"
        results.append(UrlRefreshResult(requested_url=url, status=status))
    return results

