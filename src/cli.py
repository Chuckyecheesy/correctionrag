"""``pei-rag`` command line (spec.md §4).

Only ingestion is wired so far. Asking a question needs the full graph plus the verification
models, and arrives with that layer; the entry point is fixed now so the documented command
name cannot drift.

Stdlib ``argparse`` rather than a decorator framework: the command surface is two flags,
and keeping it stdlib means the CLI imports cleanly without the optional runtime stack.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from config import AppConfig, load_preset
from errors import PeiRagError
from ingestion.chunker import BgeTokenCounter
from ingestion.embedding import FastEmbedSparseEncoder, OllamaDenseEncoder
from ingestion.indexer import QdrantIndexer
from ingestion.pipeline import ingest_directory
from ingestion.records import IngestStats
from ingestion.url_source import fetch_url, refresh_url_sources
from state import RAGState
from timing import now_ms


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pei-rag")
    subcommands = parser.add_subparsers(dest="command", required=True)
    ingest = subcommands.add_parser("ingest", help="build both Qdrant collections")
    ingest.add_argument(
        "raw_dir",
        nargs="?",
        type=Path,
        default=None,
        help="directory of source documents (default: data/raw when --url is given)",
    )
    ingest.add_argument(
        "--url",
        action="append",
        default=[],
        metavar="URL",
        help="fetch an http(s) page into <raw_dir>/urls and ingest its local snapshot",
    )
    ingest.add_argument("--preset", default="lite", choices=("lite", "full"))
    ingest.add_argument(
        "--wipe",
        action="store_true",
        help="delete and recreate both collections first (requires --yes)",
    )
    ingest.add_argument(
        "--yes", action="store_true", help="confirm the destructive --wipe"
    )
    refresh = subcommands.add_parser(
        "refresh", help="re-fetch stored URL sources and ingest changes"
    )
    refresh.add_argument(
        "raw_dir",
        nargs="?",
        type=Path,
        default=Path("data/raw"),
        help="directory of source documents (default: data/raw)",
    )
    refresh.add_argument("--preset", default="lite", choices=("lite", "full"))
    ask = subcommands.add_parser("ask", help="answer a question from the indexed corpus")
    ask.add_argument("query", help="question to answer")
    ask.add_argument("--preset", default="lite", choices=("lite", "full"))
    ask.add_argument(
        "--json", action="store_true", help="print the full RAGTrace state as JSON"
    )
    eval_cmd = subcommands.add_parser(
        "eval", help="run repeatable benchmark metrics"
    )
    eval_cmd.add_argument(
        "--dataset",
        default="ragtruth",
        choices=(
            "ragtruth",
            "ragtruth_e2e",
            "faithbench",
            "answerability",
            "latency",
        ),
    )
    eval_cmd.add_argument(
        "--data",
        type=Path,
        default=None,
        help="JSONL dataset path (default: data/benchmarks/<dataset>.jsonl)",
    )
    eval_cmd.add_argument(
        "--limit",
        type=int,
        default=None,
        help="sample N records, or latency repeats when DATASET=latency",
    )
    eval_cmd.add_argument("--seed", type=int, default=None)
    eval_cmd.add_argument("--preset", default="lite", choices=("lite", "full"))
    eval_cmd.add_argument(
        "--json", action="store_true", help="print the report as JSON"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "ask":
        return _ask(args.query, args.preset, as_json=bool(args.json))
    if args.command == "refresh":
        return _refresh(args.raw_dir, args.preset)
    if args.command == "eval":
        return _eval(
            args.dataset,
            args.preset,
            data=args.data,
            limit=args.limit,
            seed=args.seed,
            as_json=bool(args.json),
        )
    if args.command != "ingest":  # pragma: no cover - argparse enforces the choices
        parser.error(f"unknown command {args.command!r}")
        return 2
    if args.raw_dir is None and not args.url:
        parser.error("ingest needs a raw_dir or at least one --url")
    if args.wipe and not args.yes:
        print("--wipe deletes both collections and requires --yes", file=sys.stderr)
        return 1
    raw_dir: Path = args.raw_dir if args.raw_dir is not None else Path("data/raw")
    try:
        cfg = load_preset(args.preset)
        for url in args.url:
            fetch_url(url, raw_dir)
        stats = _run_ingest(
            raw_dir,
            cfg,
            wipe=bool(args.wipe),
            confirmed=bool(args.yes),
        )
    except PeiRagError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(
        f"ingested {stats.documents} document(s): "
        f"{stats.parents} parents, {stats.children} children"
    )
    return 0


def _run_ingest(
    raw_dir: Path,
    cfg: AppConfig,
    *,
    wipe: bool = False,
    confirmed: bool = False,
    skip_unchanged_local: bool = False,
) -> IngestStats:
    return ingest_directory(
        raw_dir,
        cfg,
        counter=BgeTokenCounter(cfg.chunking.tokenizer),
        dense=OllamaDenseEncoder(cfg),
        sparse=FastEmbedSparseEncoder(cfg),
        indexer=QdrantIndexer(cfg),
        wipe=wipe,
        confirmed=confirmed,
        skip_unchanged_local=skip_unchanged_local,
    )


def _refresh(raw_dir: Path, preset: str) -> int:
    """Re-fetch stored URL sources, ingest changes, and report each outcome."""
    try:
        cfg = load_preset(preset)
        results = refresh_url_sources(raw_dir)
        if not results:
            print(f"no stored URL sources below {raw_dir}")
            return 0
        stats = _run_ingest(raw_dir, cfg, skip_unchanged_local=True)
    except PeiRagError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    for result in results:
        print(f"{result.status}: {result.requested_url}")
    counts = Counter(result.status for result in results)
    print(
        f"checked {len(results)} URL source(s): "
        f"{counts['changed']} changed, {counts['unchanged']} unchanged, "
        f"{counts['removed']} removed; ingested {stats.documents} document(s): "
        f"{stats.parents} parents, {stats.children} children"
    )
    return 0


def _eval(
    dataset: str,
    preset: str,
    *,
    data: Path | None,
    limit: int | None,
    seed: int | None,
    as_json: bool,
) -> int:
    """Print repeatable benchmark metrics; exit 1 on a hard-fail target."""
    from benchmarks import format_report, run_eval

    try:
        report = run_eval(
            dataset, preset=preset, data=data, limit=limit, seed=seed
        )
    except PeiRagError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    return 1 if report.get("hard_fail") is True else 0


def _ask(query: str, preset: str, *, as_json: bool) -> int:
    """Run one question through retrieval, drafting, verification and assembly."""
    from graph.build import build_graph
    from retrieval.hybrid import build_retriever

    try:
        cfg = load_preset(preset)
        graph = build_graph(cfg, build_retriever(cfg))
        initial = RAGState(
            query=query,
            query_id=uuid.uuid4().hex,
            request_started_ms=now_ms(),
        )
        result = graph.invoke(initial.model_dump())
    except PeiRagError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    state = result if isinstance(result, dict) else result.model_dump()
    if as_json:
        print(json.dumps(_json_state(state, initial), indent=2))
    else:
        print(state.get("final_answer") or "")
    return 0


def _json_state(state: dict[str, Any], initial: RAGState) -> dict[str, Any]:
    """The final state as plain JSON, not pydantic reprs.

    LangGraph hands back live objects (``TraceEvent``, ``Telemetry``, ``ScoredChild``), and
    ``json.dumps(..., default=str)`` turned every one of them into a repr string, which made
    the trace unreadable by anything but a human. Validating the merged state into
    ``RAGState`` and dumping it in JSON mode gives enums and nested models their contract
    shape, and raises on an object the contract does not admit instead of stringifying it.
    """
    merged = {**initial.model_dump(), **state}
    return RAGState.model_validate(merged).model_dump(mode="json")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
