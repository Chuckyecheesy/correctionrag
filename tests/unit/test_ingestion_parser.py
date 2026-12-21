"""Parser structure detection (spec.md §8.1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from errors import IngestionError
from ingestion.parser import parse_file


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_markdown_headings_nest_into_heading_paths(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "report.md",
        "# Annual report\n\nRevenue section body.\n\n"
        "## 3. Results\n\nResults body.\n\n"
        "### 3.2 Revenue\n\nRevenue grew 21 percent in 2021 across every region.\n",
    )

    document = parse_file(path)

    assert [section.heading_path for section in document.sections] == [
        ["Annual report"],
        ["Annual report", "3. Results"],
        ["Annual report", "3. Results", "3.2 Revenue"],
    ]
    assert "21 percent" in document.sections[-1].text
    assert document.title == "Annual report"


def test_doc_id_is_content_addressed(tmp_path: Path) -> None:
    path = write(tmp_path, "a.md", "# A\n\nSome body text.\n")
    before = parse_file(path).doc_id
    assert before == parse_file(path).doc_id

    path.write_text("# A\n\nDifferent body text.\n", encoding="utf-8")
    assert parse_file(path).doc_id != before


def test_numbered_lines_are_the_last_resort_structure(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "notes.txt",
        "Preface paragraph.\n"
        "1 Introduction\nBody of the introduction.\n"
        "1.1 Detail\nMore detail here.\n",
    )

    document = parse_file(path)

    assert document.sections[1].heading_path == ["1 Introduction"]
    assert document.sections[2].heading_path == ["1 Introduction", "1.1 Detail"]


def test_unstructured_text_is_one_section_named_by_the_stem(tmp_path: Path) -> None:
    path = write(tmp_path, "memo.txt", "Just a short unstructured memo about costs.\n")

    document = parse_file(path)

    assert len(document.sections) == 1
    assert document.sections[0].heading_path == ["memo"]


def test_html_headings_split_sections(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "page.html",
        "<h1>Report</h1><p>Intro text.</p><h2>Results</h2><p>Revenue grew.</p>",
    )

    document = parse_file(path)

    assert [section.heading_path for section in document.sections] == [
        ["Report"],
        ["Report", "Results"],
    ]


def test_markdown_code_fences_do_not_split_sections(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "code.md",
        "# Guide\n\n```bash\n# not a heading\necho hi\n```\n\nAfter the block.\n",
    )

    document = parse_file(path)

    assert len(document.sections) == 1
    assert "# not a heading" in document.sections[0].text


def test_html_script_and_style_are_not_body_text(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "page.html",
        "<html><head><style>.x{color:red}</style></head><body>"
        "<h1>Report</h1><script>var secret = 'PWNED';</script><p>Real body.</p>"
        "</body></html>",
    )

    document = parse_file(path)

    text = " ".join(section.text for section in document.sections)
    assert "PWNED" not in text
    assert "color:red" not in text
    assert "Real body." in text


def test_source_sidecar_attaches_source_url(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "policy.html",
        "<h1>Retention Policy</h1><p>Deleted records are kept for 21 days.</p>",
    )
    path.with_suffix(".source.json").write_text(
        '{"source_url": "https://docs.example.com/retention"}', encoding="utf-8"
    )

    document = parse_file(path)

    assert document.source_url == "https://docs.example.com/retention"
    assert document.requested_url == "https://docs.example.com/retention"
    assert document.previous_source_urls == []
    assert document.title == "Retention Policy"


def test_source_sidecar_tracks_requested_and_previous_redirect_urls(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "policy.html",
        "<h1>Retention Policy</h1><p>Deleted records are kept for 21 days.</p>",
    )
    path.with_suffix(".source.json").write_text(
        '{"source_url": "https://docs.example.com/new", '
        '"requested_url": "http://docs.example.com/start", '
        '"previous_source_urls": ["https://docs.example.com/old"]}',
        encoding="utf-8",
    )

    document = parse_file(path)

    assert document.source_url == "https://docs.example.com/new"
    assert document.requested_url == "http://docs.example.com/start"
    assert document.previous_source_urls == ["https://docs.example.com/old"]


def test_source_sidecar_removed_tombstone_marks_document(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "policy.html",
        "<h1>Retention Policy</h1><p>Deleted records are kept for 21 days.</p>",
    )
    path.with_suffix(".source.json").write_text(
        '{"source_url": "https://docs.example.com/retention", '
        '"requested_url": "https://docs.example.com/retention", '
        '"removed": true, "http_status": 410}',
        encoding="utf-8",
    )

    assert parse_file(path).removed is True

    path.with_suffix(".source.json").write_text(
        '{"source_url": "https://docs.example.com/retention", '
        '"removed": true, "http_status": 200}',
        encoding="utf-8",
    )

    with pytest.raises(IngestionError, match="http_status 404 or 410"):
        parse_file(path)


def test_malformed_fetch_metadata_fails_closed(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "policy.html",
        "<h1>Retention Policy</h1><p>Deleted records are kept for 21 days.</p>",
    )
    path.with_suffix(".source.json").write_text(
        '{"source_url": "https://docs.example.com/retention", '
        '"removed": "yes"}',
        encoding="utf-8",
    )

    with pytest.raises(IngestionError, match="removed must be a boolean"):
        parse_file(path)


def test_source_sidecar_unchanged_marks_document(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "policy.html",
        "<h1>Retention Policy</h1><p>Deleted records are kept for 21 days.</p>",
    )
    path.with_suffix(".source.json").write_text(
        '{"source_url": "https://docs.example.com/retention", '
        '"unchanged": true, "http_status": 304, "content_sha256": "abc123"}',
        encoding="utf-8",
    )

    assert parse_file(path).unchanged is True


def test_bad_unchanged_metadata_fails_closed(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "policy.html",
        "<h1>Retention Policy</h1><p>Deleted records are kept for 21 days.</p>",
    )
    sidecar = path.with_suffix(".source.json")
    base = '{"source_url": "https://docs.example.com/retention"'

    for extra, match in (
        (', "unchanged": "yes"', "unchanged must be a boolean"),
        (', "unchanged": true', "needs content_sha256"),
        (
            ', "unchanged": true, "content_sha256": "abc", '
            '"removed": true, "http_status": 404',
            "cannot be both removed and unchanged",
        ),
    ):
        sidecar.write_text(base + extra + "}", encoding="utf-8")
        with pytest.raises(IngestionError, match=match):
            parse_file(path)


def test_local_files_have_no_source_url(tmp_path: Path) -> None:
    document = parse_file(write(tmp_path, "memo.md", "# Memo\n\nBody text.\n"))

    assert document.source_url is None
    assert document.requested_url is None
    assert document.previous_source_urls == []
    assert document.removed is False
    assert document.unchanged is False


def test_url_snapshots_with_identical_content_get_distinct_doc_ids(
    tmp_path: Path,
) -> None:
    """Two requested URLs redirecting to one page must not share doc_id."""
    html = "<h1>Policy</h1><p>Deleted records remain recoverable for 21 days.</p>"
    paths = []
    for name, requested in (
        ("a.html", "http://example.com/start-a"),
        ("b.html", "http://example.com/start-b"),
    ):
        path = write(tmp_path, name, html)
        metadata = (
            '{"source_url": "http://example.com/shared", '
            f'"requested_url": "{requested}", "previous_source_urls": []}}'
        )
        path.with_suffix(".source.json").write_text(metadata, encoding="utf-8")
        paths.append(path)

    first = parse_file(paths[0])
    second = parse_file(paths[1])

    assert first.doc_id != second.doc_id
    assert parse_file(paths[0]).doc_id == first.doc_id


@pytest.mark.parametrize(
    "metadata",
    [
        "not json",
        '{"source_url": "file:///etc/passwd"}',
        '{"source_url": 3}',
        '{"source_url": "https://example.com", "requested_url": "file:///etc/passwd"}',
        '{"source_url": "https://example.com", "previous_source_urls": "nope"}',
        "[]",
    ],
)
def test_bad_source_sidecar_fails_closed(tmp_path: Path, metadata: str) -> None:
    path = write(tmp_path, "policy.html", "<h1>Policy</h1><p>Body text.</p>")
    path.with_suffix(".source.json").write_text(metadata, encoding="utf-8")

    with pytest.raises(IngestionError, match="source metadata"):
        parse_file(path)


def test_unsupported_and_empty_files_raise(tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="unsupported"):
        parse_file(write(tmp_path, "image.png", "not really an image"))

    with pytest.raises(IngestionError, match="no extractable text"):
        parse_file(write(tmp_path, "blank.md", "# Heading only\n"))
