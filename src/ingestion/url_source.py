"""Fetch a web page into a local snapshot at ingest time (spec.md §8.4).

The request path never calls this module: `pei-rag ask` is served only from the stored
corpus. A snapshot is saved under `<raw_dir>/urls/` as HTML plus a `.source.json` sidecar
holding the page's final http(s) URL. The sidecar is what makes the Sources link survive a
later `pei-rag ingest ./data/raw` without network access.

Only http and https URLs are accepted. The body is capped so a huge or streaming response
cannot exhaust memory, and every fetch/decode failure becomes `IngestionError`.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from errors import IngestionError
from ingestion.parser import source_sidecar_for

MAX_URL_BYTES = 5 * 1024 * 1024
URL_TIMEOUT_S = 30.0
USER_AGENT = "pei-rag/0.1 (+https://github.com/Chuckyecheesy/correctionrag)"
URL_SNAPSHOT_DIR = "urls"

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


def _existing_source_urls(sidecar: Path) -> list[str]:
    """Old source URLs recorded by the snapshot being replaced (redirect history)."""
    if not sidecar.is_file():
        return []
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(payload, dict):
        return []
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


def fetch_url(url: str, raw_dir: Path, *, timeout_s: float = URL_TIMEOUT_S) -> Path:
    """Fetch one HTML page and store its snapshot plus source-URL sidecar.

    The snapshot is parsed by the normal ingestion pipeline; its text is the only evidence
    later gates can quote.
    """
    url = validate_source_url(url)
    request = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
        },
    )
    try:
        with urlopen(request, timeout=timeout_s) as response:
            body = response.read(MAX_URL_BYTES + 1)
            final_url = response.geturl()
            charset = response.headers.get_content_charset()
    except (HTTPError, URLError, OSError, ValueError) as exc:
        raise IngestionError(f"could not fetch source URL {url}: {exc}") from exc
    if len(body) > MAX_URL_BYTES:
        raise IngestionError(
            f"source URL exceeds the {MAX_URL_BYTES}-byte limit: {url}"
        )
    final_url = validate_source_url(final_url)

    snapshot = snapshot_path_for(url, raw_dir)
    sidecar = source_sidecar_for(snapshot)
    previous_source_urls = [
        old for old in _existing_source_urls(sidecar) if old != final_url
    ]
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_text(_decode(body, charset), encoding="utf-8")
    sidecar.write_text(
        json.dumps(
            {
                "source_url": final_url,
                "requested_url": url,
                "previous_source_urls": previous_source_urls,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return snapshot
