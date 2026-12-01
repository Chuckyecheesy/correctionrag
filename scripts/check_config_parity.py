#!/usr/bin/env python3
"""CI gate for design law L12 / spec.md §6.4: preset parity.

Exit 0 when both presets validate and differ only inside ``PRESET_DIFF_ALLOWLIST``.
Exit 1 otherwise, printing every offending leaf path.

Run from anywhere: ``python scripts/check_config_parity.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import (  # noqa: E402  (path bootstrap must precede the import)
    PRESET_DIFF_ALLOWLIST,
    flatten_config,
    load_preset,
    load_raw_preset,
    parity_violations,
)
from errors import ConfigError, ModelFamilyCollision  # noqa: E402


def main() -> int:
    try:
        lite_raw = load_raw_preset("lite")
        full_raw = load_raw_preset("full")
    except ConfigError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1

    for name in ("lite", "full"):
        try:
            load_preset(name)
        except ModelFamilyCollision as exc:
            print(f"FAIL {name}.yaml: {exc}", file=sys.stderr)
            return 1
        except ConfigError as exc:
            print(f"FAIL {name}.yaml does not validate:\n{exc}", file=sys.stderr)
            return 1

    violations = parity_violations(lite_raw, full_raw)
    if violations:
        print("FAIL preset parity (design law L12, spec.md §6.4):", file=sys.stderr)
        for line in violations:
            print(f"  - {line}", file=sys.stderr)
        print("\nOnly these paths may differ:", file=sys.stderr)
        for path in sorted(PRESET_DIFF_ALLOWLIST):
            print(f"  + {path}", file=sys.stderr)
        return 1

    leaves = flatten_config(lite_raw)
    identical = sum(1 for path in leaves if path not in PRESET_DIFF_ALLOWLIST)
    print(
        f"OK preset parity: {identical} identical leaves across lite/full, "
        f"{len(PRESET_DIFF_ALLOWLIST)} allowlisted paths"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
