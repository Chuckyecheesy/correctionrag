"""Parent/child windows: containment, overlap, section boundaries, drops (spec.md §8.2)."""

from __future__ import annotations

from pathlib import Path

from config import AppConfig, load_preset
from ingestion.chunker import chunk_document, split_sentences
from ingestion.parser import parse_file
from models import Document, Section

SENTENCE = "Revenue grew by ten percent in the region during the year."


class WordCounter:
    def count(self, text: str) -> int:
        return len(text.split())


def make_document(*sections: tuple[list[str], str]) -> Document:
    return Document(
        doc_id="d_0123456789ab",
        title="Report",
        source_path="report.md",
        sections=[
            Section(heading_path=heading, text=text, order=order)
            for order, (heading, text) in enumerate(sections)
        ],
    )


def many_sentences(count: int) -> str:
    return " ".join([SENTENCE] * count)


def test_children_are_fully_contained_in_their_parent() -> None:
    cfg: AppConfig = load_preset("lite")
    document = make_document((["Results"], many_sentences(60)))

    parents, children = chunk_document(document, WordCounter(), cfg)

    assert parents and children
    for parent in parents:
        for child in children:
            if child.parent_id == parent.parent_id:
                assert child.text in parent.text


def test_children_overlap_and_advance() -> None:
    cfg: AppConfig = load_preset("lite")
    document = make_document((["Results"], many_sentences(80)))

    _, children = chunk_document(document, WordCounter(), cfg)

    assert len(children) > 1
    first_sentences = split_sentences(children[0].text)
    second_sentences = split_sentences(children[1].text)
    assert first_sentences[-1] in second_sentences
    assert children[0].ordinal == 0
    assert children[1].ordinal == 1


def test_parents_inherit_the_document_source_url() -> None:
    cfg: AppConfig = load_preset("lite")
    url = "https://docs.example.com/retention"
    requested = "http://docs.example.com/start"
    document = make_document((["Results"], many_sentences(60))).model_copy(
        update={"source_url": url, "requested_url": requested}
    )

    parents, _ = chunk_document(document, WordCounter(), cfg)

    assert parents
    assert {parent.source_url for parent in parents} == {url}
    assert {parent.requested_url for parent in parents} == {requested}


def test_parents_never_cross_a_section_boundary() -> None:
    cfg: AppConfig = load_preset("lite")
    document = make_document(
        (["Revenue"], many_sentences(120)),
        (["Costs"], many_sentences(120)),
    )

    parents, _ = chunk_document(document, WordCounter(), cfg)

    assert {tuple(parent.heading_path) for parent in parents} == {
        ("Revenue",),
        ("Costs",),
    }
    for parent in parents:
        section_text = next(
            section.text
            for section in document.sections
            if section.heading_path == parent.heading_path
        )
        assert parent.text in section_text


def test_demo_corpus_documents_all_produce_parent_chunks() -> None:
    cfg: AppConfig = load_preset("lite")
    corpus = Path(__file__).resolve().parents[2] / "examples" / "demo_corpus"
    files = sorted(corpus.glob("*.md"))

    assert [path.name for path in files] == [
        "alder_city.md",
        "returns.md",
        "shipping.md",
    ]
    for path in files:
        document = parse_file(path)
        parents, children = chunk_document(document, WordCounter(), cfg)
        assert parents, path.name
        assert children, path.name


def test_short_parents_are_dropped() -> None:
    cfg: AppConfig = load_preset("lite")
    document = make_document((["Memo"], " ".join(["short"] * 20)))

    parents, children = chunk_document(document, WordCounter(), cfg)

    assert parents == []
    assert children == []


def test_a_sentence_larger_than_the_parent_target_is_split() -> None:
    cfg: AppConfig = load_preset("lite")
    run_on = " ".join(["word"] * 5000)
    document = make_document((["Table"], run_on))

    parents, children = chunk_document(document, WordCounter(), cfg)

    assert len(parents) > 1
    assert max(parent.token_count for parent in parents) <= cfg.chunking.parent_tokens
    assert all(parent.text in run_on for parent in parents)
    assert children


def test_ids_are_deterministic_and_unique() -> None:
    cfg: AppConfig = load_preset("lite")
    document = make_document((["Results"], many_sentences(150)))

    first = chunk_document(document, WordCounter(), cfg)
    second = chunk_document(document, WordCounter(), cfg)

    assert [parent.parent_id for parent in first[0]] == [
        parent.parent_id for parent in second[0]
    ]
    ids = [parent.parent_id for parent in first[0]] + [
        child.child_id for child in first[1]
    ]
    assert len(ids) == len(set(ids))
