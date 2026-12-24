#!/usr/bin/env python3
"""Convert official RAGTruth and FaithBench files into the eval JSONL format.

RAGTruth (raw pair):
    python scripts/convert_benchmarks.py ragtruth \
        --responses response.jsonl --source-info source_info.jsonl \
        --output data/benchmarks/ragtruth.jsonl

RAGTruth (merged baseline JSONL):
    python scripts/convert_benchmarks.py ragtruth --input test.jsonl \
        --output data/benchmarks/ragtruth.jsonl

FaithBench (one or more release batch JSON files, or binarized JSONL):
    python scripts/convert_benchmarks.py faithbench \
        --input data_for_release/batch_*.json \
        --output data/benchmarks/faithbench.jsonl

This file is the command-line wrapper. Python callers import ``convert_ragtruth``,
``convert_faithbench`` and ``write_jsonl`` from the ``benchmarks`` package.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from benchmarks.convert import (  # noqa: E402
    convert_faithbench,
    convert_ragtruth,
    write_jsonl,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="dataset", required=True)
    ragtruth = subcommands.add_parser("ragtruth", help="convert RAGTruth files")
    ragtruth.add_argument("--responses", type=Path, help="official response.jsonl")
    ragtruth.add_argument("--source-info", type=Path, help="official source_info.jsonl")
    ragtruth.add_argument("--input", type=Path, help="merged baseline JSONL (test.jsonl)")
    ragtruth.add_argument(
        "--split", default="test", choices=("train", "test", "all"), help="raw split"
    )
    ragtruth.add_argument("--output", type=Path, required=True)
    faithbench = subcommands.add_parser("faithbench", help="convert FaithBench files")
    faithbench.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="release batch JSON files or binarized JSONL files",
    )
    faithbench.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.dataset == "ragtruth":
            if args.input is not None and (
                args.responses is not None or args.source_info is not None
            ):
                raise ValueError("use either --input or --responses/--source-info, not both")
            if args.input is None and (
                args.responses is None or args.source_info is None
            ):
                raise ValueError(
                    "ragtruth needs --input or both --responses and --source-info"
                )
            records = convert_ragtruth(
                responses=args.responses,
                source_info=args.source_info,
                merged=args.input,
                split=args.split,
            )
        else:
            records = convert_faithbench(args.input)
        count = write_jsonl(args.output, records)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {count} record(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
