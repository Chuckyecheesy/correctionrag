"""The docs/constants gate must catch the drift it exists for, not just exit 0.

A checker that always passes is worse than none: it certifies the bug. Each test here feeds
it the exact regression that motivated it (a stale ``.cursorrules`` quote cap) or a hole it
would otherwise miss (a dropped row, a stale Appendix A value).
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from pathlib import Path
from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_doc_sync.py"
REPO_ROOT = SCRIPT.parents[1]


def _load_checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_doc_sync", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_doc_sync"] = module
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


def _copy_documents(destination: Path) -> Path:
    for name in checker.DOCUMENTS:
        shutil.copy(REPO_ROOT / name, destination / name)
    return destination


def test_repository_is_in_sync() -> None:
    assert checker.check(REPO_ROOT) == []


def test_stale_threshold_value_is_reported(tmp_path: Path) -> None:
    """The regression: .cursorrules still advertised a 1,200-character quote cap."""
    root = _copy_documents(tmp_path)
    rules = root / checker.RULES
    text = rules.read_text(encoding="utf-8")
    rules.write_text(
        re.sub(r"(quote_max_chars\s+)600", r"\g<1>1200", text), encoding="utf-8"
    )

    problems = checker.check(root)

    assert any(".cursorrules" in p and "quote_max_chars" in p for p in problems), problems


def test_dropped_threshold_row_is_reported(tmp_path: Path) -> None:
    root = _copy_documents(tmp_path)
    claude = root / checker.CLAUDE
    text = claude.read_text(encoding="utf-8")
    claude.write_text(
        re.sub(r"max_parents(\s+)4", r"max_parents_per_pass\g<1>4", text),
        encoding="utf-8",
    )

    problems = checker.check(root)

    assert any("CLAUDE.md" in p and "max_parents" in p for p in problems), problems


def test_stale_appendix_value_is_reported(tmp_path: Path) -> None:
    root = _copy_documents(tmp_path)
    spec = root / checker.SPEC
    text = spec.read_text(encoding="utf-8")
    spec.write_text(
        text.replace("MAX_QUOTE_CHARS = 600", "MAX_QUOTE_CHARS = 1200"), encoding="utf-8"
    )

    problems = checker.check(root)

    assert any("MAX_QUOTE_CHARS" in p and "spec.md" in p for p in problems), problems


def test_undocumented_constant_is_reported() -> None:
    text = (REPO_ROOT / checker.SPEC).read_text(encoding="utf-8")

    problems = checker.check_appendix(text, {"QUOTED_NEW_LIMIT": 7})

    assert any("QUOTED_NEW_LIMIT" in p for p in problems), problems
