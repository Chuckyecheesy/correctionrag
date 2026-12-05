#!/usr/bin/env python3
"""CI gate for design law L13 / spec.md §20.9 and §21.1: constants vs documents.

``spec.md`` wins every disagreement, but a value that never reached a document is a bug in
the document, not a design decision — and review has already missed one: ``.cursorrules``
advertised a 1,200-character quote cap, and front-only truncation, two commits after
``MAX_QUOTE_CHARS`` became 600.

Three mechanical checks:

1. Appendix A documents every public constant in ``src/constants.py``, and nothing the
   module no longer defines.
2. Every ``NAME = value`` mention of a constant in the three files carries the module's
   value (``98`` and ``98.0`` both pass; ``1200`` does not).
3. The ``CLAUDE.md`` §7 and ``.cursorrules`` threshold blocks still list their rows, and
   every ``name value`` mention anywhere in the files matches the constant — so prose that
   quotes a stale number fails even when the table was updated.

Formatting is free; the numbers are not. Run from anywhere:
``python scripts/check_doc_sync.py``.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import constants as C  # noqa: E402  (path bootstrap must precede the import)

SPEC = "spec.md"
CLAUDE = "CLAUDE.md"
RULES = ".cursorrules"
DOCUMENTS: tuple[str, ...] = (SPEC, CLAUDE, RULES)

#: ``snake_case`` name a design document uses -> the constant it summarises.
SNAKE_CASE: dict[str, str] = {
    "rerank_low": "RERANK_LOW",
    "rerank_high": "RERANK_HIGH",
    "score_window": "SCORE_WINDOW",
    "child_top_k": "CHILD_TOP_K",
    "prefetch_k": "PREFETCH_K",
    "max_parents": "MAX_PARENTS",
    "rrf_k": "RRF_K",
    "quote_partial_ratio": "QUOTE_PARTIAL_RATIO_MIN",
    "quote_min_chars": "MIN_QUOTE_CHARS",
    "quote_max_chars": "MAX_QUOTE_CHARS",
    "negation_window": "NEGATION_WINDOW_CHARS",
    "nli_entailment_min": "NLI_ENTAILMENT_MIN",
    "nli_contradiction_max": "NLI_CONTRADICTION_MAX",
    "max_retries": "MAX_RETRIES",
    "max_confidence_rewrites": "MAX_CONFIDENCE_REWRITES",
    "max_repair_retrievals": "MAX_REPAIR_RETRIEVALS",
    "max_retrieval_passes": "MAX_RETRIEVAL_PASSES",
    "max_claims_per_draft": "MAX_CLAIMS_PER_DRAFT",
    "max_claims_per_parent": "MAX_CLAIMS_PER_PARENT",
    "max_llm_calls": "MAX_LLM_CALLS",
    "parent_tokens": "PARENT_TOKENS",
    "child_tokens": "CHILD_TOKENS",
    "child_overlap": "CHILD_OVERLAP",
}

#: Rows the ``.cursorrules`` threshold block is expected to keep. It states the loop bounds
#: in its prohibitions section instead of the table, so they are not required here.
RULES_ROWS: tuple[str, ...] = (
    "rerank_low",
    "rerank_high",
    "score_window",
    "child_top_k",
    "prefetch_k",
    "max_parents",
    "rrf_k",
    "quote_partial_ratio",
    "quote_min_chars",
    "quote_max_chars",
    "negation_window",
    "nli_entailment_min",
    "nli_contradiction_max",
)

_NUMBER = r"-?\d+(?:\.\d+)?"
_STRING = r"""["']([^"']*)["']"""
_APPENDIX_HEADING = "## Appendix A"
_CLAUDE_HEADING = "## 7. Numbers that define the product"
_RULES_HEADING = "## Thresholds — do not edit without a new test"


def public_constants() -> dict[str, Any]:
    """Every module-level constant: ``UPPERCASE``, no leading underscore."""
    return {
        name: value
        for name, value in vars(C).items()
        if name.isupper() and not name.startswith("_")
    }


def fenced_block(text: str, heading: str) -> str:
    """The first code fence after ``heading``, without the fence lines."""
    at = text.find(heading)
    if at < 0:
        raise LookupError(f"missing heading {heading!r}")
    opened = text.find("```", at)
    if opened < 0:
        raise LookupError(f"no code fence under {heading!r}")
    body_at = text.find("\n", opened)
    closed = text.find("```", body_at + 1) if body_at >= 0 else -1
    if body_at < 0 or closed < 0:
        raise LookupError(f"unterminated code fence under {heading!r}")
    return text[body_at + 1 : closed]


def value_mentions(text: str, name: str) -> list[tuple[str, str]]:
    """Every ``NAME = 600`` / ``NAME 600`` / ``NAME: 0.45`` / ``NAME = "x"`` mention."""
    numbers = re.findall(
        rf"(?<![\w]){re.escape(name)}(?![\w])\s*(?:=|:)?\s*({_NUMBER})", text
    )
    strings = re.findall(rf"(?<![\w]){re.escape(name)}(?![\w])\s*=\s*{_STRING}", text)
    return [("number", value) for value in numbers] + [
        ("text", value) for value in strings
    ]


def matches(expected: Any, kind: str, raw: str) -> bool:
    if kind == "number":
        if isinstance(expected, bool) or not isinstance(expected, (int, float)):
            return True
        return abs(float(raw) - float(expected)) < 1e-9
    if kind == "text":
        if not isinstance(expected, str):
            return True
        return raw == expected
    return True


def check_appendix(text: str, constants: dict[str, Any]) -> list[str]:
    """Appendix A is the documented mirror of the module: complete and one-to-one."""
    try:
        block = fenced_block(text, _APPENDIX_HEADING)
    except LookupError as exc:
        return [f"{SPEC}: {exc}"]
    documented = {
        match.group(1)
        for match in re.finditer(r"^([A-Z][A-Z0-9_]*)\s*=", block, re.MULTILINE)
    }
    problems = [
        f"{SPEC}: Appendix A does not document `{name}` from src/constants.py"
        for name in sorted(set(constants) - documented)
    ]
    problems += [
        f"{SPEC}: Appendix A documents `{name}`, which src/constants.py no longer defines"
        for name in sorted(documented - set(constants))
    ]
    return problems


def check_rows(
    doc: str, text: str, heading: str, rows: Iterable[str]
) -> list[str]:
    """The named threshold table still has its rows (values are checked separately)."""
    try:
        block = fenced_block(text, heading)
    except LookupError as exc:
        return [f"{doc}: {exc}"]
    return [
        f"{doc}: the threshold block no longer lists `{row}`"
        for row in rows
        if not re.search(rf"(?<![\w]){re.escape(row)}(?![\w])", block)
    ]


def check_threshold_values(
    doc: str, text: str, constants: dict[str, Any]
) -> list[str]:
    """Every snake_case mention, in a table or in prose, must match its constant."""
    problems: list[str] = []
    for name, constant_name in SNAKE_CASE.items():
        expected = constants[constant_name]
        for kind, raw in value_mentions(text, name):
            if not matches(expected, kind, raw):
                problems.append(
                    f"{doc}: `{name}` is written as {raw}, src/constants.py has "
                    f"{constant_name} = {expected}"
                )
    return problems


def check_constant_values(doc: str, text: str, constants: dict[str, Any]) -> list[str]:
    """Every ``NAME = value`` mention of a public constant must match the module."""
    problems: list[str] = []
    for name, expected in sorted(constants.items()):
        if not isinstance(expected, (int, float, str)) or isinstance(expected, bool):
            continue
        for kind, raw in value_mentions(text, name):
            if not matches(expected, kind, raw):
                problems.append(
                    f"{doc}: `{name}` is written as {raw}, src/constants.py has {expected!r}"
                )
    return problems


def check(root: Path = REPO_ROOT) -> list[str]:
    constants = public_constants()
    texts = {
        name: (root / name).read_text(encoding="utf-8") for name in DOCUMENTS
    }
    problems = check_appendix(texts[SPEC], constants)
    problems += check_rows(CLAUDE, texts[CLAUDE], _CLAUDE_HEADING, tuple(SNAKE_CASE))
    problems += check_rows(RULES, texts[RULES], _RULES_HEADING, RULES_ROWS)
    for doc, text in texts.items():
        problems += check_threshold_values(doc, text, constants)
        problems += check_constant_values(doc, text, constants)
    return problems


def main() -> int:
    problems = check(REPO_ROOT)
    if problems:
        print(
            "FAIL docs/constants sync (design law L13, spec.md §20.9/§21.1):",
            file=sys.stderr,
        )
        for line in problems:
            print(f"  - {line}", file=sys.stderr)
        print(
            "\nspec.md is authoritative: fix the document, or change "
            "src/constants.py and every site listed in §21.",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK docs/constants sync: {len(public_constants())} constants in Appendix A, "
        f"{len(SNAKE_CASE)} named thresholds across {len(DOCUMENTS)} documents"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
