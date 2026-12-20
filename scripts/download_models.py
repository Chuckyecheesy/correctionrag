#!/usr/bin/env python3
"""Download the local models a preset needs (spec.md §3, §3.1).

Ollama tags are pulled with ``ollama pull``; Hugging Face checkpoints (reranker, NLI,
tokenizer) are fetched into the local HF cache; the fastembed BM25 model is warmed into
its cache. Run once before ``pei-rag ingest`` or ``pei-rag ask``.

Run from anywhere: ``python scripts/download_models.py --preset lite``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import AppConfig, load_preset  # noqa: E402


def _ollama_tags(cfg: AppConfig) -> list[str]:
    tags = [
        cfg.models.drafter.tag,
        cfg.models.critic.tag,
        cfg.models.rewriter.tag,
        cfg.models.embedder.tag,
    ]
    return list(dict.fromkeys(tags))


def _hf_repos(cfg: AppConfig) -> list[str]:
    repos = [
        cfg.models.reranker.tag,
        cfg.models.nli.tag,
        cfg.chunking.tokenizer,
    ]
    return list(dict.fromkeys(repos))


def _pull_ollama(tags: list[str]) -> None:
    if shutil.which("ollama") is None:
        raise SystemExit(
            "ollama was not found on PATH; install Ollama from https://ollama.com"
        )
    for tag in tags:
        print(f"ollama pull {tag}", flush=True)
        subprocess.run(["ollama", "pull", tag], check=True)


def _download_hf(repos: list[str]) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is missing; install the project with: pip install -e ."
        ) from exc
    for repo in repos:
        print(f"huggingface {repo}", flush=True)
        snapshot_download(repo_id=repo)


def _warm_fastembed(tag: str) -> None:
    try:
        from fastembed import SparseTextEmbedding
    except ImportError as exc:
        raise SystemExit(
            "fastembed is missing; install the project with: pip install -e ."
        ) from exc
    print(f"fastembed {tag}", flush=True)
    SparseTextEmbedding(model_name=tag, language="english")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="lite", choices=("lite", "full"))
    args = parser.parse_args()
    cfg = load_preset(args.preset)
    _pull_ollama(_ollama_tags(cfg))
    _download_hf(_hf_repos(cfg))
    _warm_fastembed(cfg.models.sparse.tag)
    print(f"models ready for preset {args.preset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
