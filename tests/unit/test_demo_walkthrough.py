"""The offline demo walkthrough shows all three paths and their gate traces."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "demo_walkthrough.py"


def test_demo_walkthrough_shows_verified_partial_and_refused_paths() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "=== VERIFIED ===" in out
    assert "=== PARTIAL_VERIFIED ===" in out
    assert "=== INSUFFICIENT_RETRIEVAL ===" in out
    assert "Exit reason: VERIFIED" in out
    assert "Exit reason: PARTIAL_VERIFIED" in out
    assert "Exit reason: INSUFFICIENT_RETRIEVAL" in out
    assert "Gate A [c01]: PASS" in out
    assert "Gate B [c02]: FAIL" in out
    assert "Gate traces: skipped (retrieval band is HARD_LOW; 0 LLM calls)" in out
    assert "Insufficient verified evidence in the sources" in out
    assert "scripted model replies" in out
