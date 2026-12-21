"""URL source ingestion: snapshot -> local corpus -> verified, clickable citation (§8.4)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request

import pytest

from config import AppConfig, load_preset
from errors import IngestionError
from graph.assembly import assemble_answer
from graph.claims import claim_fingerprint
from ingestion import url_source
from ingestion.pipeline import ingest_directory
from ingestion.records import ChildRecord, IngestStats, ParentRecord, Sparse
from ingestion.url_source import fetch_url, refresh_url_sources
from models import (
    AtomicClaim,
    ExitReason,
    PEIDraftOutput,
    ScoredChild,
)
from state import RAGState
from verification.deterministic import gate_a

QUOTE = "Deleted records remain recoverable for 21 days before permanent removal."
PAGE = (
    "<html><body><h1>Records Retention Policy</h1><p>Policy overview.</p>"
    "<h2>Deleted records</h2><p>"
    + " ".join([QUOTE] * 40)
    + "</p></body></html>"
)
REQUESTED_URL = "http://docs.example.com/retention"
FINAL_URL = "https://docs.example.com/retention"


class WordCounter:
    def count(self, text: str) -> int:
        return len(text.split())


class FakeDense:
    def __init__(self, dim: int) -> None:
        self._dim = dim
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[1.0] + [0.0] * (self._dim - 1) for _ in texts]


class FakeSparse:
    def __init__(self) -> None:
        self.calls = 0

    def configure_avg_len(self, avg_len: float) -> None:
        del avg_len

    def embed(self, texts: list[str]) -> list[Sparse]:
        self.calls += 1
        return [Sparse(indices=[7], values=[1.0]) for _ in texts]

    def embed_queries(self, texts: list[str]) -> list[Sparse]:
        return self.embed(texts)


class MemoryIndexer:
    def __init__(self) -> None:
        self.parents: dict[str, ParentRecord] = {}
        self.children: dict[str, ChildRecord] = {}
        self.deleted_urls: list[str] = []
        self.deleted_calls: list[tuple[str, tuple[str, ...], str | None]] = []

    def ensure_collections(self) -> None:
        return None

    def indexed_doc_ids(self) -> set[str]:
        return {record.parent.doc_id for record in self.parents.values()}

    def recreate(self) -> None:
        self.parents.clear()
        self.children.clear()

    def delete_url_source(
        self,
        source_url: str,
        *,
        previous_source_urls: Sequence[str] = (),
        requested_url: str | None = None,
    ) -> None:
        self.deleted_urls.append(source_url)
        self.deleted_calls.append((source_url, tuple(previous_source_urls), requested_url))
        targets = {source_url, *previous_source_urls}
        stale: set[str] = set()
        for parent_id, record in self.parents.items():
            parent = record.parent
            if parent.requested_url is None:
                if parent.source_url in targets:
                    stale.add(parent_id)
            elif requested_url is not None and parent.requested_url == requested_url:
                stale.add(parent_id)
        for parent_id in stale:
            del self.parents[parent_id]
        for child_id in [
            child_id
            for child_id, record in self.children.items()
            if record.child.parent_id in stale
        ]:
            del self.children[child_id]

    def upsert_children(self, records: list[ChildRecord]) -> None:
        for record in records:
            self.children[record.child.child_id] = record

    def upsert_parents(self, records: list[ParentRecord]) -> None:
        for record in records:
            self.parents[record.parent.parent_id] = record


class FakeHeaders:
    def __init__(self, extra: dict[str, str] | None = None) -> None:
        self._extra = extra or {}

    def get_content_charset(self) -> str:
        return "utf-8"

    def get(self, name: str, default: str | None = None) -> str | None:
        return self._extra.get(name, default)


class FakeResponse:
    def __init__(
        self,
        body: bytes,
        url: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._body = body
        self._url = url
        self.headers = FakeHeaders(headers)

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _ingest(
    tmp_path: Path, cfg: AppConfig, indexer: MemoryIndexer | None = None
) -> MemoryIndexer:
    indexer = indexer or MemoryIndexer()
    stats: IngestStats = ingest_directory(
        tmp_path,
        cfg,
        counter=WordCounter(),
        dense=FakeDense(cfg.models.embedder.dense_dim),
        sparse=FakeSparse(),
        indexer=indexer,
    )
    assert stats.documents == 1
    return indexer


def test_url_snapshot_is_verified_and_rendered_as_clickable_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_urlopen(request: object, timeout: float) -> FakeResponse:
        del request, timeout
        return FakeResponse(PAGE.encode("utf-8"), FINAL_URL)

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    cfg = load_preset("lite")

    snapshot = fetch_url(REQUESTED_URL, tmp_path)
    indexer = _ingest(tmp_path, cfg)

    assert snapshot.is_file()
    assert len(indexer.parents) == 1
    record = next(iter(indexer.parents.values()))
    parent = record.parent
    assert parent.source_url == FINAL_URL
    assert QUOTE in parent.text

    claim = AtomicClaim.model_validate(
        {
            "claim_id": "c01",
            "point": "Deleted records remain recoverable for 21 days.",
            "evidence": [{"parent_id": parent.parent_id, "exact_quote": QUOTE}],
            "interpretation": "The window sets the rollback period for accidental deletes.",
        }
    )
    gate = gate_a(claim, parent, cfg)
    assert gate.passed
    assert gate.quote_match == "EXACT"

    state = RAGState.model_validate(
        {
            "query": "What is the retention period for deleted records?",
            "band": "HIGH",
            "top_score": 0.9,
            "candidates": [
                ScoredChild(
                    child_id=next(iter(indexer.children.values())).child.child_id,
                    parent_id=parent.parent_id,
                    text=parent.text,
                    rerank_score=0.9,
                )
            ],
            "parents_by_id": {parent.parent_id: parent},
            "draft": PEIDraftOutput(claims=[claim]),
            "locked_claims": [claim],
            "gate_a": {claim_fingerprint(claim): gate},
        }
    )

    answer, reason = assemble_answer(state)

    assert reason is ExitReason.VERIFIED
    encoded = quote(QUOTE, safe="")
    assert (
        f"- [{parent.parent_id}] [Records Retention Policy]"
        f"({FINAL_URL}#:~:text={encoded})"
    ) in answer
    assert f"> {QUOTE}  (note 1)" in answer
    assert "1. Deleted records remain recoverable for 21 days." in answer


def test_unchanged_refresh_keeps_snapshot_and_skips_reembedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = {"not_modified": False}
    requests: list[Request] = []

    def fake_urlopen(request: Request, timeout: float) -> FakeResponse:
        del timeout
        requests.append(request)
        if state["not_modified"]:
            raise HTTPError(request.full_url, 304, "Not Modified", None, None)
        return FakeResponse(
            PAGE.encode("utf-8"),
            FINAL_URL,
            headers={"ETag": '"v1"'},
        )

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    cfg = load_preset("lite")
    snapshot = fetch_url(REQUESTED_URL, tmp_path)
    snapshot_bytes = snapshot.read_bytes()
    dense = FakeDense(cfg.models.embedder.dense_dim)
    sparse = FakeSparse()
    indexer = MemoryIndexer()

    def ingest() -> IngestStats:
        return ingest_directory(
            tmp_path,
            cfg,
            counter=WordCounter(),
            dense=dense,
            sparse=sparse,
            indexer=indexer,
        )

    assert ingest().documents == 1
    old_parent = next(iter(indexer.parents.values())).parent
    deletes_before = list(indexer.deleted_urls)
    dense.calls = 0
    sparse.calls = 0

    state["not_modified"] = True
    assert fetch_url(REQUESTED_URL, tmp_path) == snapshot
    assert requests[-1].get_header("If-none-match") == '"v1"'
    metadata = json.loads(snapshot.with_suffix(".source.json").read_text())
    assert metadata["http_status"] == 304
    assert metadata["unchanged"] is True

    stats = ingest()
    assert stats.documents == 0
    assert dense.calls == 0
    assert sparse.calls == 0
    assert snapshot.read_bytes() == snapshot_bytes
    assert indexer.deleted_urls == deletes_before
    assert next(iter(indexer.parents.values())).parent.parent_id == old_parent.parent_id
    assert len(indexer.parents) == 1


def test_reingesting_changed_url_replaces_old_chunks_without_wipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    quote_v2 = "Deleted records remain recoverable for 30 days before permanent removal."
    page_v2 = PAGE.replace(QUOTE, quote_v2)
    current = {"html": PAGE}

    def fake_urlopen(request: object, timeout: float) -> FakeResponse:
        del request, timeout
        return FakeResponse(current["html"].encode("utf-8"), FINAL_URL)

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    cfg = load_preset("lite")

    first_snapshot = fetch_url(REQUESTED_URL, tmp_path)
    indexer = _ingest(tmp_path, cfg)
    old_parent = next(iter(indexer.parents.values())).parent
    assert quote_v2 not in old_parent.text

    before = json.loads(first_snapshot.with_suffix(".source.json").read_text())
    current["html"] = page_v2
    second_snapshot = fetch_url(REQUESTED_URL, tmp_path)
    drift = json.loads(second_snapshot.with_suffix(".source.json").read_text())
    assert drift["content_changed"] is True
    assert drift["previous_content_sha256"] == before["content_sha256"]
    assert drift["content_sha256"] != before["content_sha256"]
    indexer = _ingest(tmp_path, cfg, indexer)

    assert second_snapshot == first_snapshot
    assert len(indexer.parents) == 1
    remaining = next(iter(indexer.parents.values())).parent
    assert remaining.parent_id != old_parent.parent_id
    assert remaining.source_url == FINAL_URL
    assert quote_v2 in remaining.text
    assert QUOTE not in remaining.text
    assert {record.child.parent_id for record in indexer.children.values()} == {
        remaining.parent_id
    }
    assert indexer.deleted_urls == [FINAL_URL, FINAL_URL]


def test_reingesting_when_redirect_target_changes_replaces_old_source_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    quote_v2 = "Deleted records remain recoverable for 30 days before permanent removal."
    old_final = "https://docs.example.com/v1"
    new_final = "https://docs.example.com/v2"
    current = {"html": PAGE, "final": old_final}

    def fake_urlopen(request: object, timeout: float) -> FakeResponse:
        del request, timeout
        return FakeResponse(current["html"].encode("utf-8"), current["final"])

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    cfg = load_preset("lite")

    fetch_url(REQUESTED_URL, tmp_path)
    indexer = _ingest(tmp_path, cfg)
    old_parent = next(iter(indexer.parents.values())).parent
    assert old_parent.source_url == old_final
    assert old_parent.requested_url == REQUESTED_URL

    current["html"] = PAGE.replace(QUOTE, quote_v2)
    current["final"] = new_final
    snapshot = fetch_url(REQUESTED_URL, tmp_path)
    metadata = json.loads(
        snapshot.with_suffix(".source.json").read_text(encoding="utf-8")
    )
    assert metadata["source_url"] == new_final
    assert metadata["requested_url"] == REQUESTED_URL
    assert metadata["previous_source_urls"] == [old_final]

    indexer = _ingest(tmp_path, cfg, indexer)

    assert len(indexer.parents) == 1
    remaining = next(iter(indexer.parents.values())).parent
    assert remaining.parent_id != old_parent.parent_id
    assert remaining.source_url == new_final
    assert remaining.requested_url == REQUESTED_URL
    assert quote_v2 in remaining.text
    assert QUOTE not in remaining.text
    assert indexer.deleted_calls[-1] == (new_final, (old_final,), REQUESTED_URL)
    assert indexer.deleted_urls == [old_final, new_final]


def test_two_requested_urls_capturing_identical_content_keep_separate_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same page captured at the same time: IDs must differ per requested URL."""
    requested_a = "http://docs.example.com/start-a"
    requested_b = "http://docs.example.com/start-b"
    shared_final = "https://docs.example.com/shared"
    new_final = "https://docs.example.com/new-a"
    quote_v2 = "Deleted records remain recoverable for 30 days before permanent removal."
    pages = {
        requested_a: {"html": PAGE, "final": shared_final},
        requested_b: {"html": PAGE, "final": shared_final},
    }

    def fake_urlopen(request: Request, timeout: float) -> FakeResponse:
        del timeout
        entry = pages[request.full_url]
        return FakeResponse(entry["html"].encode("utf-8"), entry["final"])

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    cfg = load_preset("lite")
    raw_a = tmp_path / "raw_a"
    raw_b = tmp_path / "raw_b"
    raw_a.mkdir()
    raw_b.mkdir()
    indexer = MemoryIndexer()

    fetch_url(requested_a, raw_a)
    fetch_url(requested_b, raw_b)
    indexer = _ingest(raw_a, cfg, indexer)
    indexer = _ingest(raw_b, cfg, indexer)

    assert len(indexer.parents) == 2
    top_a = next(
        record.parent
        for record in indexer.parents.values()
        if record.parent.requested_url == requested_a
    )
    top_b = next(
        record.parent
        for record in indexer.parents.values()
        if record.parent.requested_url == requested_b
    )
    assert top_a.parent_id != top_b.parent_id
    assert top_a.source_url == top_b.source_url == shared_final
    child_parents = {record.child.parent_id for record in indexer.children.values()}
    assert child_parents == {top_a.parent_id, top_b.parent_id}

    pages[requested_a] = {"html": PAGE.replace(QUOTE, quote_v2), "final": new_final}
    fetch_url(requested_a, raw_a)
    indexer = _ingest(raw_a, cfg, indexer)

    assert len(indexer.parents) == 2
    remaining_a = next(
        record.parent
        for record in indexer.parents.values()
        if record.parent.requested_url == requested_a
    )
    remaining_b = next(
        record.parent
        for record in indexer.parents.values()
        if record.parent.requested_url == requested_b
    )
    assert remaining_a.parent_id != top_a.parent_id
    assert remaining_a.source_url == new_final
    assert quote_v2 in remaining_a.text
    assert remaining_b.parent_id == top_b.parent_id
    assert remaining_b.source_url == shared_final
    assert QUOTE in remaining_b.text


@pytest.mark.parametrize("status", [404, 410])
def test_removed_page_refresh_deletes_stale_chunks_and_keeps_other_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    other_url = "https://docs.example.com/other"
    other_page = PAGE.replace(QUOTE, "Other policies apply to archived records.")
    state = {"removed": False}

    def fake_urlopen(request: Request, timeout: float) -> FakeResponse:
        del timeout
        if state["removed"] and request.full_url == REQUESTED_URL:
            raise HTTPError(request.full_url, status, "Gone", None, None)
        if request.full_url == REQUESTED_URL:
            return FakeResponse(PAGE.encode("utf-8"), FINAL_URL)
        return FakeResponse(other_page.encode("utf-8"), other_url)

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    cfg = load_preset("lite")
    indexer = MemoryIndexer()

    fetch_url(REQUESTED_URL, tmp_path)
    fetch_url(other_url, tmp_path)
    stats = ingest_directory(
        tmp_path,
        cfg,
        counter=WordCounter(),
        dense=FakeDense(cfg.models.embedder.dense_dim),
        sparse=FakeSparse(),
        indexer=indexer,
    )
    assert stats.documents == 2
    assert len(indexer.parents) == 2

    state["removed"] = True
    snapshot = fetch_url(REQUESTED_URL, tmp_path)
    metadata = json.loads(snapshot.with_suffix(".source.json").read_text())
    assert metadata["removed"] is True
    assert metadata["http_status"] == status

    stats = ingest_directory(
        tmp_path,
        cfg,
        counter=WordCounter(),
        dense=FakeDense(cfg.models.embedder.dense_dim),
        sparse=FakeSparse(),
        indexer=indexer,
    )
    assert stats.documents == 1
    remaining = next(iter(indexer.parents.values())).parent
    assert remaining.source_url == other_url
    assert QUOTE not in remaining.text
    assert {record.child.parent_id for record in indexer.children.values()} == {
        remaining.parent_id
    }


def test_removed_only_refresh_clears_stale_chunks_without_wipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = {"removed": False}

    def fake_urlopen(request: Request, timeout: float) -> FakeResponse:
        del request, timeout
        if state["removed"]:
            raise HTTPError(REQUESTED_URL, 404, "Not Found", None, None)
        return FakeResponse(PAGE.encode("utf-8"), FINAL_URL)

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    cfg = load_preset("lite")

    fetch_url(REQUESTED_URL, tmp_path)
    indexer = _ingest(tmp_path, cfg)
    assert indexer.parents

    state["removed"] = True
    fetch_url(REQUESTED_URL, tmp_path)
    stats = ingest_directory(
        tmp_path,
        cfg,
        counter=WordCounter(),
        dense=FakeDense(cfg.models.embedder.dense_dim),
        sparse=FakeSparse(),
        indexer=indexer,
    )

    assert stats.documents == 0
    assert indexer.parents == {}
    assert indexer.children == {}
    assert indexer.deleted_calls[-1] == (FINAL_URL, (), REQUESTED_URL)


def test_freshness_check_refreshes_and_skips_reembedding_unchanged_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed_url = "https://docs.example.com/changed"
    same_url = "https://docs.example.com/same"
    gone_url = "https://docs.example.com/gone"
    quote_v2 = "Deleted records remain recoverable for 30 days before permanent removal."
    pages = {
        changed_url: PAGE,
        same_url: PAGE.replace(
            QUOTE, "Archived records follow a separate schedule for review."
        ),
        gone_url: PAGE.replace(
            QUOTE, "Temporary records are cleared at the end of each quarter."
        ),
    }
    state = {"refresh": False}

    def fake_urlopen(request: Request, timeout: float) -> FakeResponse:
        del timeout
        url = request.full_url
        if not state["refresh"]:
            return FakeResponse(
                pages[url].encode("utf-8"), url, headers={"ETag": '"v1"'}
            )
        if url == changed_url:
            return FakeResponse(
                PAGE.replace(QUOTE, quote_v2).encode("utf-8"),
                url,
                headers={"ETag": '"v2"'},
            )
        if url == same_url:
            raise HTTPError(url, 304, "Not Modified", None, None)
        raise HTTPError(url, 404, "Not Found", None, None)

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    cfg = load_preset("lite")
    dense = FakeDense(cfg.models.embedder.dense_dim)
    sparse = FakeSparse()
    indexer = MemoryIndexer()
    for url in (changed_url, same_url, gone_url):
        fetch_url(url, tmp_path)

    def ingest() -> IngestStats:
        return ingest_directory(
            tmp_path,
            cfg,
            counter=WordCounter(),
            dense=dense,
            sparse=sparse,
            indexer=indexer,
        )

    assert ingest().documents == 3
    old_parents = {
        record.parent.requested_url: record.parent
        for record in indexer.parents.values()
    }
    assert set(old_parents) == {changed_url, same_url, gone_url}
    deletes_before = len(indexer.deleted_calls)
    dense.calls = 0
    sparse.calls = 0
    state["refresh"] = True

    results = refresh_url_sources(tmp_path)
    assert {result.requested_url: result.status for result in results} == {
        changed_url: "changed",
        same_url: "unchanged",
        gone_url: "removed",
    }

    stats = ingest()

    assert stats.documents == 1
    assert dense.calls == 2
    assert sparse.calls == 1
    parents = {
        record.parent.requested_url: record.parent
        for record in indexer.parents.values()
    }
    assert set(parents) == {changed_url, same_url}
    assert parents[changed_url].parent_id != old_parents[changed_url].parent_id
    assert quote_v2 in parents[changed_url].text
    assert parents[same_url].parent_id == old_parents[same_url].parent_id
    assert parents[same_url].text == old_parents[same_url].text
    assert set(indexer.deleted_calls[deletes_before:]) == {
        (changed_url, (), changed_url),
        (gone_url, (), gone_url),
    }


def test_freshness_check_skips_unchanged_local_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = tmp_path / "local.md"
    local.write_text("# Local Policy\n\n" + " ".join([QUOTE] * 40) + "\n", encoding="utf-8")
    state = {"not_modified": False}

    def fake_urlopen(request: Request, timeout: float) -> FakeResponse:
        del timeout
        if state["not_modified"]:
            raise HTTPError(request.full_url, 304, "Not Modified", None, None)
        return FakeResponse(
            PAGE.encode("utf-8"), FINAL_URL, headers={"ETag": '"v1"'}
        )

    monkeypatch.setattr(url_source, "urlopen", fake_urlopen)
    cfg = load_preset("lite")
    dense = FakeDense(cfg.models.embedder.dense_dim)
    sparse = FakeSparse()
    indexer = MemoryIndexer()
    fetch_url(REQUESTED_URL, tmp_path)

    def ingest(*, skip_unchanged_local: bool = False) -> IngestStats:
        return ingest_directory(
            tmp_path,
            cfg,
            counter=WordCounter(),
            dense=dense,
            sparse=sparse,
            indexer=indexer,
            skip_unchanged_local=skip_unchanged_local,
        )

    assert ingest().documents == 2
    parent_ids = set(indexer.parents)
    dense.calls = 0
    sparse.calls = 0
    state["not_modified"] = True

    results = refresh_url_sources(tmp_path)
    assert [(result.requested_url, result.status) for result in results] == [
        (REQUESTED_URL, "unchanged")
    ]
    stats = ingest(skip_unchanged_local=True)

    assert stats.documents == 0
    assert dense.calls == 0
    assert sparse.calls == 0
    assert set(indexer.parents) == parent_ids


def test_url_page_below_chunk_minimum_still_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny_url = "https://docs.example.com/tiny"
    tiny_page = "<html><body><h1>Tiny</h1><p>Too short to keep.</p></body></html>"
    monkeypatch.setattr(
        url_source,
        "urlopen",
        lambda *args, **kwargs: FakeResponse(tiny_page.encode("utf-8"), tiny_url),
    )
    cfg = load_preset("lite")
    fetch_url(tiny_url, tmp_path)

    with pytest.raises(IngestionError, match="no chunk reached"):
        ingest_directory(
            tmp_path,
            cfg,
            counter=WordCounter(),
            dense=FakeDense(cfg.models.embedder.dense_dim),
            sparse=FakeSparse(),
            indexer=MemoryIndexer(),
        )
