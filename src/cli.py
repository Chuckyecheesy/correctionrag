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
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

from config import load_preset
from errors import PeiRagError
from ingestion.chunker import BgeTokenCounter
from ingestion.embedding import FastEmbedSparseEncoder, OllamaDenseEncoder
from ingestion.indexer import QdrantIndexer
from ingestion.pipeline import ingest_directory
from state import RAGState


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pei-rag")
    subcommands = parser.add_subparsers(dest="command", required=True)
    ingest = subcommands.add_parser("ingest", help="build both Qdrant collections")
    ingest.add_argument("raw_dir", type=Path, help="directory of source documents")
    ingest.add_argument("--preset", default="lite", choices=("lite", "full"))
    ingest.add_argument(
        "--wipe",
        action="store_true",
        help="delete and recreate both collections first (requires --yes)",
    )
    ingest.add_argument(
        "--yes", action="store_true", help="confirm the destructive --wipe"
    )
    ask = subcommands.add_parser("ask", help="answer a question from the indexed corpus")
    ask.add_argument("query", help="question to answer")
    ask.add_argument("--preset", default="lite", choices=("lite", "full"))
    ask.add_argument(
        "--json", action="store_true", help="print the full RAGTrace state as JSON"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "ask":
        return _ask(args.query, args.preset, as_json=bool(args.json))
    if args.command != "ingest":  # pragma: no cover - argparse enforces the choices
        _parser().error(f"unknown command {args.command!r}")
        return 2
    if args.wipe and not args.yes:
        print("--wipe deletes both collections and requires --yes", file=sys.stderr)
        return 1
    try:
        cfg = load_preset(args.preset)
        stats = ingest_directory(
            Path(args.raw_dir),
            cfg,
            counter=BgeTokenCounter(cfg.chunking.tokenizer),
            dense=OllamaDenseEncoder(cfg),
            sparse=FastEmbedSparseEncoder(cfg),
            indexer=QdrantIndexer(cfg),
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
            request_started_ms=time.time() * 1000.0,
        )
        result = graph.invoke(initial.model_dump())
    except PeiRagError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    state = result if isinstance(result, dict) else result.model_dump()
    if as_json:
        print(json.dumps(state, indent=2, default=str))
    else:
        print(state.get("final_answer") or "")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
