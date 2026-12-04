"""Preset parity and configuration invariants (spec.md §6.4, §19.1 P1/P2).

These tests are the executable form of design law L12. They must pass without any model,
any network, or any Qdrant instance: everything here is pydantic plus two YAML files.
"""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest

import config as config_module
import constants as C
from config import (
    PRESET_DIFF_ALLOWLIST,
    flatten_config,
    load_preset,
    load_raw_preset,
    parity_violations,
    validate_config,
)
from errors import ConfigError, ModelFamilyCollision, PresetParityError

REPO_ROOT = Path(__file__).resolve().parents[2]
PARITY_SCRIPT = REPO_ROOT / "scripts" / "check_config_parity.py"
PRESETS = ("lite", "full")

#: Every tunable number must be identical across presets (spec.md §6.4). If a value here
#: drifts from constants.py, a reviewer reading one file sees a different design than the
#: engine runs — Appendix A's duplication is only safe because of this test.
CONSTANT_MAP: dict[str, object] = {
    "retrieval.child_top_k": C.CHILD_TOP_K,
    "retrieval.prefetch_k": C.PREFETCH_K,
    "retrieval.max_parents": C.MAX_PARENTS,
    "retrieval.rrf_k": C.RRF_K,
    "retrieval.score_window": C.SCORE_WINDOW,
    "gates.rerank_low": C.RERANK_LOW,
    "gates.rerank_high": C.RERANK_HIGH,
    "gates.quote_min_chars": C.MIN_QUOTE_CHARS,
    "gates.quote_max_chars": C.MAX_QUOTE_CHARS,
    "gates.quote_partial_ratio": C.QUOTE_PARTIAL_RATIO_MIN,
    "gates.negation_window": C.NEGATION_WINDOW_CHARS,
    "gates.nli_entailment_min": C.NLI_ENTAILMENT_MIN,
    "gates.nli_contradiction_max": C.NLI_CONTRADICTION_MAX,
    "limits.max_retries": C.MAX_RETRIES,
    "limits.max_confidence_rewrites": C.MAX_CONFIDENCE_REWRITES,
    "limits.max_repair_retrievals": C.MAX_REPAIR_RETRIEVALS,
    "limits.max_retrieval_passes": C.MAX_RETRIEVAL_PASSES,
    "limits.max_claims_per_draft": C.MAX_CLAIMS_PER_DRAFT,
    "limits.max_claims_per_parent": C.MAX_CLAIMS_PER_PARENT,
    "limits.max_llm_calls": C.MAX_LLM_CALLS,
    "chunking.parent_tokens": C.PARENT_TOKENS,
    "chunking.child_tokens": C.CHILD_TOKENS,
    "chunking.child_overlap": C.CHILD_OVERLAP,
}


@pytest.fixture(params=PRESETS)
def preset_name(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def raw_presets() -> dict[str, dict]:
    """Fresh, independent copies: several tests mutate these."""
    return {name: copy.deepcopy(load_raw_preset(name)) for name in PRESETS}


# ------------------------------------------------------------------------------- loading


def test_preset_loads(preset_name: str) -> None:
    cfg = load_preset(preset_name)
    assert cfg.preset == preset_name
    assert cfg.limits.max_retries == 2
    assert cfg.limits.max_llm_calls == 18


def test_num_ctx_is_not_the_ollama_default(preset_name: str) -> None:
    """4096 silently truncates the front of the prompt, deleting the system rules."""
    cfg = load_preset(preset_name)
    for role in (cfg.models.drafter, cfg.models.critic, cfg.models.rewriter):
        assert role.num_ctx == 16384
        assert role.temperature == 0.0


def test_model_families_are_disjoint(preset_name: str) -> None:
    cfg = load_preset(preset_name)
    assert cfg.models.drafter.family != cfg.models.critic.family


def test_constants_match_config(preset_name: str) -> None:
    leaves = flatten_config(load_preset(preset_name).model_dump())
    missing = sorted(set(CONSTANT_MAP) - set(leaves))
    assert not missing, f"constant map references unknown config paths: {missing}"
    mismatched = {
        path: (leaves[path], expected)
        for path, expected in CONSTANT_MAP.items()
        if leaves[path] != expected
    }
    assert not mismatched, f"{preset_name}.yaml disagrees with constants.py: {mismatched}"


# -------------------------------------------------------------------------------- parity


def test_key_sets_are_identical(raw_presets: dict[str, dict]) -> None:
    lite = set(flatten_config(raw_presets["lite"]))
    full = set(flatten_config(raw_presets["full"]))
    assert lite == full, (
        f"only in lite: {sorted(lite - full)}; only in full: {sorted(full - lite)}"
    )


def test_only_allowlisted_leaves_differ(raw_presets: dict[str, dict]) -> None:
    violations = parity_violations(raw_presets["lite"], raw_presets["full"])
    assert violations == [], (
        "preset drift outside PRESET_DIFF_ALLOWLIST:\n" + "\n".join(violations)
    )


def test_allowlist_paths_exist_in_both_presets(raw_presets: dict[str, dict]) -> None:
    """A typo in the allowlist would silently permit nothing — or hide a real diff."""
    lite = set(flatten_config(raw_presets["lite"]))
    full = set(flatten_config(raw_presets["full"]))
    unknown = sorted(PRESET_DIFF_ALLOWLIST - (lite & full))
    assert not unknown, f"allowlist entries that are not real leaves: {unknown}"


def test_relaxed_threshold_is_a_violation(raw_presets: dict[str, dict]) -> None:
    """The exact edit the parity contract exists to catch: quietly lowering the NLI bar."""
    full = copy.deepcopy(raw_presets["full"])
    full["gates"]["nli_entailment_min"] = 0.80
    violations = parity_violations(raw_presets["lite"], full)
    assert any(v.startswith("gates.nli_entailment_min:") for v in violations), violations


def test_missing_key_is_a_violation(raw_presets: dict[str, dict]) -> None:
    full = copy.deepcopy(raw_presets["full"])
    del full["gates"]["quote_min_chars"]
    violations = parity_violations(raw_presets["lite"], full)
    assert any(v.startswith("gates.quote_min_chars:") for v in violations), violations


def test_assert_preset_parity_passes() -> None:
    config_module.assert_preset_parity()


def test_assert_preset_parity_raises(
    monkeypatch: pytest.MonkeyPatch, raw_presets: dict[str, dict]
) -> None:
    lite = copy.deepcopy(raw_presets["lite"])
    full = copy.deepcopy(raw_presets["full"])
    full["retrieval"]["max_parents"] = 6
    monkeypatch.setattr(
        config_module,
        "load_raw_preset",
        lambda name: full if name == "full" else lite,
    )
    with pytest.raises(PresetParityError):
        config_module.assert_preset_parity()


# ---------------------------------------------------------------------------- invariants


def test_model_family_collision_is_rejected(raw_presets: dict[str, dict]) -> None:
    raw = copy.deepcopy(raw_presets["lite"])
    raw["models"]["critic"]["family"] = raw["models"]["drafter"]["family"]
    with pytest.raises(ModelFamilyCollision):
        validate_config(raw)


def test_rerank_band_order_is_enforced(raw_presets: dict[str, dict]) -> None:
    raw = copy.deepcopy(raw_presets["lite"])
    raw["gates"]["rerank_high"] = 0.40
    with pytest.raises(ConfigError):
        validate_config(raw)


def test_num_ctx_floor_is_enforced(raw_presets: dict[str, dict]) -> None:
    raw = copy.deepcopy(raw_presets["lite"])
    raw["models"]["drafter"]["num_ctx"] = 4096
    with pytest.raises(ConfigError):
        validate_config(raw)


def test_temperature_is_pinned_to_zero(raw_presets: dict[str, dict]) -> None:
    raw = copy.deepcopy(raw_presets["lite"])
    raw["models"]["critic"]["temperature"] = 0.1
    with pytest.raises(ConfigError):
        validate_config(raw)


def test_llm_call_budget_covers_worst_case(raw_presets: dict[str, dict]) -> None:
    raw = copy.deepcopy(raw_presets["lite"])
    raw["limits"]["max_llm_calls"] = 10  # below 1 + 3 + 3 * 4 == 16
    with pytest.raises(ConfigError):
        validate_config(raw)


def test_child_chunk_fits_in_parent(raw_presets: dict[str, dict]) -> None:
    raw = copy.deepcopy(raw_presets["lite"])
    raw["chunking"]["child_tokens"] = 1200
    with pytest.raises(ConfigError):
        validate_config(raw)


# -------------------------------------------------------------------------------- script


def test_parity_script_exits_zero() -> None:
    result = subprocess.run(
        [sys.executable, str(PARITY_SCRIPT)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "OK preset parity" in result.stdout
