"""Parse source files into ``Document.sections[]`` (spec.md §8.1).

Boundaries, in priority order: PDF outline, DOCX heading styles, Markdown ``#``-``####``,
HTML ``h1``-``h4``, and a line-initial numbering heuristic. A file with no detectable
structure becomes one section whose ``heading_path`` is the file stem.

``doc_id`` is content-derived (``sha1`` of the bytes), so re-ingesting an unchanged file
produces identical parent ids and therefore an idempotent upsert. A URL snapshot hashes the
bytes together with ``requested_url`` so two requested URLs that capture identical page
bytes keep separate documents, parents and children instead of colliding in Qdrant.

PDF and DOCX parsing need ``pypdf`` / ``python-docx``; they are imported lazily so the
Markdown/HTML path and the test suite run without them. Both raise ``IngestionError`` with
the install hint rather than a bare ImportError.
"""

from __future__ import annotations

import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from errors import IngestionError
from models import Document, Section

MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})
HTML_SUFFIXES = frozenset({".html", ".htm"})
SUPPORTED_SUFFIXES = frozenset(
    {".md", ".markdown", ".txt", ".html", ".htm", ".pdf", ".docx"}
)

MARKDOWN_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\s+\S")
DOCX_HEADING_RE = re.compile(r"^Heading\s+(\d+)$", re.IGNORECASE)

SOURCE_SIDECAR_SUFFIX = ".source.json"
"""Sidecar written next to a saved URL snapshot; holds the page's ``source_url``."""


def doc_id_for(path: Path, *, requested_url: str | None = None) -> str:
    """``"d_" + sha1(bytes)[:12]`` — content-addressed, so an edit is a new document.

    A URL snapshot adds ``requested_url`` to the hash material: two requested URLs that
    redirect to the same page and capture identical bytes are distinct sources, so they
    must not share parent and child ids (spec.md §8.4).
    """
    material = path.read_bytes()
    if requested_url is not None:
        material += b"\x00" + requested_url.encode("utf-8")
    return "d_" + hashlib.sha1(material).hexdigest()[:12]


def source_sidecar_for(path: Path) -> Path:
    """The ``<stem>.source.json`` sidecar for a saved URL snapshot."""
    return path.with_suffix(SOURCE_SIDECAR_SUFFIX)


def _is_http_url(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme in {"http", "https"} and bool(parts.netloc)


def _optional_str(sidecar: Path, payload: dict[str, Any], key: str) -> None:
    value = payload.get(key)
    if value is not None and not isinstance(value, str):
        raise IngestionError(f"source metadata {sidecar} {key} must be a string or null")


def source_metadata_for(
    sidecar: Path,
) -> tuple[str | None, str | None, list[str], bool, bool]:
    """Read one ``.source.json`` sidecar into its validated metadata.

    A missing sidecar gives defaults; malformed metadata fails closed with
    ``IngestionError``. Older sidecars without fetch-metadata fields stay valid
    (defaults: not removed, not unchanged, no hash).
    """
    if not sidecar.is_file():
        return None, None, [], False, False
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IngestionError(f"cannot read source metadata {sidecar}: {exc}") from exc
    if not isinstance(payload, dict):
        raise IngestionError(f"source metadata {sidecar} must be a JSON object")
    source_url = payload.get("source_url")
    if not isinstance(source_url, str) or not _is_http_url(source_url):
        raise IngestionError(
            f"source metadata {sidecar} must hold an http(s) source_url"
        )
    requested_url = payload.get("requested_url", source_url)
    if not isinstance(requested_url, str) or not _is_http_url(requested_url):
        raise IngestionError(
            f"source metadata {sidecar} must hold an http(s) requested_url"
        )
    previous = payload.get("previous_source_urls", [])
    if not isinstance(previous, list) or not all(
        isinstance(url, str) and _is_http_url(url) for url in previous
    ):
        raise IngestionError(
            f"source metadata {sidecar} previous_source_urls must be http(s) URLs"
        )
    for key in (
        "fetched_at",
        "content_sha256",
        "etag",
        "last_modified",
        "previous_content_sha256",
    ):
        _optional_str(sidecar, payload, key)
    http_status = payload.get("http_status")
    if http_status is not None and (
        isinstance(http_status, bool) or not isinstance(http_status, int)
    ):
        raise IngestionError(
            f"source metadata {sidecar} http_status must be an integer or null"
        )
    content_changed = payload.get("content_changed", False)
    if not isinstance(content_changed, bool):
        raise IngestionError(
            f"source metadata {sidecar} content_changed must be a boolean"
        )
    removed = payload.get("removed", False)
    if not isinstance(removed, bool):
        raise IngestionError(f"source metadata {sidecar} removed must be a boolean")
    if removed and http_status not in {404, 410}:
        raise IngestionError(
            f"source metadata {sidecar} removed snapshot needs http_status 404 or 410"
        )
    unchanged = payload.get("unchanged", False)
    if not isinstance(unchanged, bool):
        raise IngestionError(
            f"source metadata {sidecar} unchanged must be a boolean"
        )
    if removed and unchanged:
        raise IngestionError(
            f"source metadata {sidecar} cannot be both removed and unchanged"
        )
    content_sha256 = payload.get("content_sha256")
    if unchanged and not (isinstance(content_sha256, str) and content_sha256):
        raise IngestionError(
            f"source metadata {sidecar} unchanged snapshot needs content_sha256"
        )
    return source_url, requested_url, list(previous), removed, unchanged


def parse_file(path: Path) -> Document:
    """Parse one supported file. Unsupported or empty input raises ``IngestionError``."""
    path = path.resolve()
    if not path.is_file():
        raise IngestionError(f"not a file: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise IngestionError(f"unsupported source file type {suffix!r}: {path}")
    stem = path.stem

    if suffix in MARKDOWN_SUFFIXES:
        sections = _markdown_sections(path.read_text(encoding="utf-8"), stem)
    elif suffix in HTML_SUFFIXES:
        sections = _html_sections(path.read_text(encoding="utf-8"), stem)
    elif suffix == ".pdf":
        sections = _pdf_sections(path)
    elif suffix == ".docx":
        sections = _docx_sections(path)
    else:
        sections = _numbered_sections(
            path.read_text(encoding="utf-8").splitlines(), stem
        )

    sections = [
        Section(heading_path=section.heading_path, text=section.text, order=index)
        for index, section in enumerate(s for s in sections if s.text.strip())
    ]
    if not sections:
        raise IngestionError(f"no extractable text in {path}")

    title = sections[0].heading_path[-1] if sections[0].heading_path else stem
    source_url, requested_url, previous_source_urls, removed, unchanged = (
        source_metadata_for(source_sidecar_for(path))
    )
    return Document(
        doc_id=doc_id_for(path, requested_url=requested_url),
        title=title,
        source_path=str(path),
        sections=sections,
        source_url=source_url,
        requested_url=requested_url,
        previous_source_urls=previous_source_urls,
        removed=removed,
        unchanged=unchanged,
    )


def _markdown_sections(text: str, stem: str) -> list[Section]:
    stack: list[str] = []
    body: list[str] = []
    sections: list[Section] = []
    fence: str | None = None

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append(
                Section(
                    heading_path=list(stack) or [stem],
                    text=content,
                    order=len(sections),
                )
            )
        body.clear()

    for line in text.splitlines():
        stripped = line.lstrip()
        marker = stripped[:3]
        if fence is None and marker in {"```", "~~~"}:
            fence = marker
            body.append(line)
            continue
        if fence is not None:
            # A ``# comment`` inside a code fence is code, not a heading.
            body.append(line)
            if stripped.startswith(fence):
                fence = None
            continue
        match = MARKDOWN_HEADING_RE.match(line)
        if match is None:
            body.append(line)
            continue
        flush()
        level = len(match.group(1))
        stack = [*stack[: level - 1], match.group(2).strip()]
    flush()
    return sections


def _numbered_sections(lines: list[str], stem: str) -> list[Section]:
    """Last-resort structure: a line starting with ``1``, ``1.2`` or ``1.2.3``."""
    stack: list[str] = []
    body: list[str] = []
    sections: list[Section] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append(
                Section(
                    heading_path=list(stack) or [stem],
                    text=content,
                    order=len(sections),
                )
            )
        body.clear()

    for line in lines:
        match = NUMBERED_HEADING_RE.match(line.strip())
        if match is None:
            body.append(line)
            continue
        flush()
        depth = match.group(1).count(".")
        stack = [*stack[:depth], line.strip()]
    flush()
    return sections


class _HeadingCollector(HTMLParser):
    """Collect text between ``h1``-``h4`` headings, ignoring inline markup."""

    HEADINGS = frozenset({"h1", "h2", "h3", "h4"})
    #: Content of these tags is never body text: script/style would poison BM25, and head
    #: repeats the title and metadata as if it were a paragraph.
    SKIPPED = frozenset({"script", "style", "noscript", "head", "template"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.sections: list[tuple[list[str], str]] = []
        self._body: list[str] = []
        self._heading_level = 0
        self._heading_text: list[str] = []
        self._skip_depth = 0

    def _flush(self) -> None:
        text = " ".join("".join(self._body).split())
        if text:
            self.sections.append((list(self.stack), text))
        self._body.clear()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag in self.SKIPPED:
            self._skip_depth += 1
            return
        if tag in self.HEADINGS:
            self._flush()
            self._heading_level = int(tag[1])
        elif tag in {"p", "br", "li", "div", "tr"}:
            self._body.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIPPED:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag in self.HEADINGS and self._heading_level:
            title = " ".join("".join(self._heading_text).split())
            self.stack = [*self.stack[: self._heading_level - 1], title]
            self._heading_level = 0
            self._heading_text.clear()
        elif tag in {"p", "li", "div", "tr"}:
            self._body.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._heading_level:
            self._heading_text.append(data)
        else:
            self._body.append(data)


def _html_sections(text: str, stem: str) -> list[Section]:
    collector = _HeadingCollector()
    collector.feed(text)
    collector.close()
    collector._flush()
    return [
        Section(heading_path=path or [stem], text=body, order=order)
        for order, (path, body) in enumerate(collector.sections)
    ]


def _pdf_sections(path: Path) -> list[Section]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency is in pyproject
        raise IngestionError(
            "PDF ingestion needs pypdf; install it with: pip install pypdf"
        ) from exc

    reader = PdfReader(str(path))
    marks: list[tuple[int, list[str]]] = []
    stack: list[tuple[int, str]] = []

    def walk(items: list[Any], level: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, level + 1)
                continue
            title = getattr(item, "title", None)
            if title is None:
                continue
            stack[:] = [entry for entry in stack if entry[0] < level]
            stack.append((level, str(title)))
            try:
                page = reader.get_destination_page_number(item)
            except Exception:
                continue
            if page is None:
                continue
            marks.append((page, [name for _, name in stack]))

    walk(list(reader.outline), 1)
    marks.sort(key=lambda mark: mark[0])

    sections: list[Section] = []
    heading_path: list[str] = []
    marker = 0
    for page_number, page in enumerate(reader.pages):
        while marker < len(marks) and marks[marker][0] <= page_number:
            heading_path = marks[marker][1]
            marker += 1
        text = page.extract_text() or ""
        if text.strip():
            sections.append(
                Section(
                    heading_path=list(heading_path) or [path.stem],
                    text=text,
                    order=len(sections),
                )
            )
    return sections


def _docx_sections(path: Path) -> list[Section]:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover - dependency is in pyproject
        raise IngestionError(
            "DOCX ingestion needs python-docx; install it with: pip install python-docx"
        ) from exc

    document = docx.Document(str(path))
    stack: list[str] = []
    body: list[str] = []
    sections: list[Section] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            sections.append(
                Section(
                    heading_path=list(stack) or [path.stem],
                    text=text,
                    order=len(sections),
                )
            )
        body.clear()

    for paragraph in document.paragraphs:
        style = paragraph.style.name if paragraph.style is not None else ""
        match = DOCX_HEADING_RE.match(style)
        if match is None:
            body.append(paragraph.text)
            continue
        flush()
        level = int(match.group(1))
        stack = [*stack[: level - 1], paragraph.text.strip()]
    flush()
    return sections
