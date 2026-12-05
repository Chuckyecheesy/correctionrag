"""PEP 292 prompt templates (spec.md §7).

Rendering uses ``string.Template`` so the literal JSON braces in a prompt body cannot be
mistaken for ``str.format`` fields. A missing key raises ``KeyError`` — a prompt that
renders with a hole in it is a bug, not a degraded prompt.
"""

from __future__ import annotations

from pathlib import Path
from string import Template

_PROMPT_DIR = Path(__file__).resolve().parent


def render(name: str, /, **values: str) -> str:
    """Substitute ``$name`` placeholders in ``<name>.md``. Every value must be a string."""
    template = Template((_PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8"))
    return template.substitute(values)
