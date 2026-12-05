"""``pei-rag`` command line (spec.md §4).

Only ingestion is wired so far. Asking a question needs the full graph plus the verification
models, and arrives with that layer; the entry point is fixed now so the documented command
name cannot drift.

Stdlib ``argparse`` rather than a decorator framework: the command surface is two flags,
and keeping it stdlib means the CLI imports cleanly without the optional runtime stack.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from config import load_preset
from errors import PeiRagError
from ingestion.chunker import BgeTokenCounter
from ingestion.embedding import FastEmbedSparseEncoder, OllamaDenseEncoder
from ingestion.indexer import QdrantIndexer
from ingestion.pipeline import ingest_directory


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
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


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
