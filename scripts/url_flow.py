#!/usr/bin/env python3
"""Run the URL source flow end to end: ingest --url, refresh, then ask (spec.md §8.4).

One command chains the three operator steps and stops at the first non-zero exit code:

    python scripts/url_flow.py --url https://example.com/policy --query "Policy?"
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cli import main as cli_main  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        action="append",
        required=True,
        metavar="URL",
        help="page to ingest before refreshing stored URL sources (repeatable)",
    )
    parser.add_argument(
        "--query", required=True, help="question to ask after the refresh"
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="directory of source documents (default: data/raw)",
    )
    parser.add_argument("--preset", default="lite", choices=("lite", "full"))
    return parser


def _steps(args: argparse.Namespace) -> list[list[str]]:
    raw_dir = str(args.raw_dir)
    url_flags = [flag for url in args.url for flag in ("--url", url)]
    return [
        ["ingest", raw_dir, "--preset", args.preset, *url_flags],
        ["refresh", raw_dir, "--preset", args.preset],
        ["ask", args.query, "--preset", args.preset],
    ]


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    for step in _steps(args):
        code = cli_main(step)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
