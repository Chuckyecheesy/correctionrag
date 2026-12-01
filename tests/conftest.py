"""Shared test configuration.

``src/config.py`` is imported as ``config`` while a ``config/`` *directory* exists at the
repo root. If the repo root ever sits ahead of ``src`` on ``sys.path`` (for example under
``python -m pytest``, which puts the cwd first), ``import config`` would resolve to that
directory as a namespace package and every guardrail test would fail for the wrong reason.
Pin ``src`` to the front so the module always wins, however pytest was invoked.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"

if str(SRC) in sys.path:
    sys.path.remove(str(SRC))
sys.path.insert(0, str(SRC))
