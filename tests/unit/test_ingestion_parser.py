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


def test_unsupported_and_empty_files_raise(tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="unsupported"):
        parse_file(write(tmp_path, "image.png", "not really an image"))

    with pytest.raises(IngestionError, match="no extractable text"):
        parse_file(write(tmp_path, "blank.md", "# Heading only\n"))
