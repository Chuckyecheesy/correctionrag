"""Configuration loading, fail-fast invariants, and preset parity (spec.md §6).

Two jobs:

1. Turn ``config/{lite,full}.yaml`` into a validated ``AppConfig``, failing before the
   first request rather than on a user's 90th.
2. Enforce design law L12: the presets may differ only in ``PRESET_DIFF_ALLOWLIST``.

The default preset is ``lite``. No ML imports here — the contract and parity suite must
run with nothing but pydantic and PyYAML installed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError, field_validator, model_validator

from errors import ConfigError, ModelFamilyCollision, PresetParityError
from models import StrictModel

REPO_ROOT = Path(__file__).resolve().parents[1]
_INSTALLED_CONFIG_DIR = Path(sys.prefix) / "share" / "pei-rag" / "config"
CONFIG_DIR = (
    REPO_ROOT / "config"
    if (REPO_ROOT / "config").is_dir()
    else _INSTALLED_CONFIG_DIR
)
PRESETS: tuple[str, ...] = ("lite", "full")

_ABSENT = "<absent>"


#: The only leaf paths allowed to differ between ``lite.yaml`` and ``full.yaml``.
#: Everything else — every threshold, limit, chunk size and collection name — must be
#: identical, or the presets stop measuring the same product (spec.md §6.4).
PRESET_DIFF_ALLOWLIST: frozenset[str] = frozenset(
    {
        "preset",
        "runtime.device",
        "runtime.dtype",
        "runtime.torch_threads",
        "runtime.llm_timeout_s",
        "runtime.request_deadline_s",
        "models.drafter.tag",
        "models.drafter.family",
        "models.drafter.num_predict",
        "models.critic.tag",
        "models.critic.family",
        "models.critic.num_predict",
        "models.rewriter.tag",
        "models.rewriter.family",
        "models.nli.tag",
        "models.embedder.batch_size",
        "models.reranker.batch_size",
        "models.nli.batch_size",
    }
)


# ------------------------------------------------------------------------ config schema


class RuntimeCfg(StrictModel):
    device: Literal["cpu", "cuda"]
    dtype: Literal["float32", "float16", "bfloat16"]
    torch_threads: int = Field(ge=1, le=256)
    llm_timeout_s: int = Field(ge=10, le=3600)
    request_deadline_s: int = Field(ge=30, le=7200)


class LlmRoleCfg(StrictModel):
    provider: Literal["ollama"]
    tag: str = Field(min_length=1)
    family: str = Field(min_length=1)
    # Ollama's 4096 default truncates the FRONT of the prompt, deleting the closed-world
    # system rules without raising. The floor is enforced, not documented (spec.md §3.2).
    num_ctx: int = Field(ge=8192)
    num_predict: int = Field(gt=0, le=8192)
    temperature: float = 0.0

    @field_validator("temperature")
    @classmethod
    def _pinned_to_zero(cls, value: float) -> float:
        if value != 0.0:
            raise ValueError("temperature is pinned to 0.0 for structured roles (spec.md §3.2)")
        return value


class EmbedderCfg(StrictModel):
    provider: Literal["ollama"]
    tag: str = Field(min_length=1)
    dense_dim: int = Field(gt=0)
    batch_size: int = Field(gt=0)


class SparseCfg(StrictModel):
    provider: Literal["fastembed"]
    tag: str = Field(min_length=1)


class RerankerCfg(StrictModel):
    provider: Literal["sentence-transformers"]
    tag: str = Field(min_length=1)
    activation: Literal["sigmoid"]  # applied exactly once (spec.md §9.2)
    max_length: int = Field(ge=128, le=8192)
    batch_size: int = Field(gt=0)


class NliCfg(StrictModel):
    provider: Literal["transformers"]
    tag: str = Field(min_length=1)
    max_length: int = Field(ge=128, le=8192)
    batch_size: int = Field(gt=0)


class ModelsCfg(StrictModel):
    keep_alive: str = Field(min_length=1)
    seed: int = Field(ge=0)
    drafter: LlmRoleCfg
    critic: LlmRoleCfg
    rewriter: LlmRoleCfg
    embedder: EmbedderCfg
    sparse: SparseCfg
    reranker: RerankerCfg
    nli: NliCfg

    @model_validator(mode="after")
    def _families_are_disjoint(self) -> ModelsCfg:
        # Design law L4. Same-family judging produces correlated errors that the funnel
        # cannot detect, and it is the single most tempting change under VRAM pressure.
        if self.drafter.family == self.critic.family:
            raise ModelFamilyCollision(
                "drafter and critic must be different model families "
                f"(both are {self.drafter.family!r}); see design law L4"
            )
        return self


class RetrievalCfg(StrictModel):
    prefetch_k: int = Field(gt=0)
    child_top_k: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    score_window: float = Field(gt=0.0, le=1.0)
    max_parents: int = Field(gt=0, le=16)


class GatesCfg(StrictModel):
    rerank_low: float = Field(ge=0.0, le=1.0)
    rerank_high: float = Field(ge=0.0, le=1.0)
    quote_min_chars: int = Field(ge=8, le=200)
    quote_max_chars: int = Field(ge=200, le=8192)
    quote_partial_ratio: float = Field(ge=90.0, le=100.0)
    negation_window: int = Field(ge=0, le=2000)
    nli_entailment_min: float = Field(ge=0.0, le=1.0)
    nli_contradiction_max: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _bands_are_ordered(self) -> GatesCfg:
        if self.rerank_low >= self.rerank_high:
            raise ValueError("gates.rerank_low must be < gates.rerank_high")
        if self.quote_min_chars >= self.quote_max_chars:
            raise ValueError("gates.quote_min_chars must be < gates.quote_max_chars")
        return self


class LimitsCfg(StrictModel):
    max_retries: int = Field(ge=0, le=5)
    max_confidence_rewrites: int = Field(ge=0, le=2)
    max_repair_retrievals: int = Field(ge=0, le=2)
    max_retrieval_passes: int = Field(ge=1, le=6)
    max_claims_per_draft: int = Field(ge=1, le=8)
    max_claims_per_parent: int = Field(ge=1, le=4)
    max_llm_calls: int = Field(ge=1, le=64)

    @model_validator(mode="after")
    def _call_budget_covers_worst_case(self) -> LimitsCfg:
        # 1 rewrite + (1 + max_retries) drafts + 3 gates x claims (spec.md §11.4).
        worst_case = 1 + (1 + self.max_retries) + 3 * self.max_claims_per_draft
        if self.max_llm_calls < worst_case:
            raise ValueError(
                f"limits.max_llm_calls ({self.max_llm_calls}) is below the worst case "
                f"({worst_case}) implied by max_retries and max_claims_per_draft"
            )
        return self


class ChunkingCfg(StrictModel):
    parent_tokens: int = Field(ge=256, le=8192)
    child_tokens: int = Field(ge=64, le=2048)
    child_overlap: int = Field(ge=0, le=512)
    tokenizer: str = Field(min_length=1)

    @model_validator(mode="after")
    def _child_fits_in_parent(self) -> ChunkingCfg:
        if self.child_tokens >= self.parent_tokens:
            raise ValueError("chunking.child_tokens must be < chunking.parent_tokens")
        if self.child_overlap >= self.child_tokens:
            raise ValueError("chunking.child_overlap must be < chunking.child_tokens")
        return self


class PathsCfg(StrictModel):
    qdrant_path: str = Field(min_length=1)
    collection_children: str = Field(min_length=1)
    collection_parents: str = Field(min_length=1)


class AppConfig(StrictModel):
    preset: Literal["lite", "full"]
    runtime: RuntimeCfg
    models: ModelsCfg
    retrieval: RetrievalCfg
    gates: GatesCfg
    limits: LimitsCfg
    chunking: ChunkingCfg
    paths: PathsCfg


# ---------------------------------------------------------------------------- loading


def load_raw_preset(preset: str) -> dict[str, Any]:
    """Read one preset YAML as a plain dict, without validation."""
    path = CONFIG_DIR / f"{preset}.yaml"
    if not path.is_file():
        raise ConfigError(f"no preset file at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return data


def validate_config(raw: dict[str, Any]) -> AppConfig:
    """Validate a raw mapping. Schema errors become ConfigError; a family collision is
    raised through untouched because it is a design violation, not a typo."""
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid preset configuration:\n{exc}") from exc


def load_preset(preset: str = "lite") -> AppConfig:
    raw = load_raw_preset(preset)
    cfg = validate_config(raw)
    if cfg.preset != preset:
        raise ConfigError(f"{preset}.yaml declares preset={cfg.preset!r}")
    return cfg


# ----------------------------------------------------------------------------- parity


def flatten_config(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings to ``{"runtime.device": "cpu", ...}`` leaf paths."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten_config(value, f"{path}."))
        else:
            flat[path] = value
    return flat


def parity_violations(lite: dict[str, Any], full: dict[str, Any]) -> list[str]:
    """Return one human-readable line per leaf that differs outside the allowlist."""
    left, right = flatten_config(lite), flatten_config(full)
    violations: list[str] = []
    for path in sorted(set(left) | set(right)):
        if path in PRESET_DIFF_ALLOWLIST:
            continue
        a, b = left.get(path, _ABSENT), right.get(path, _ABSENT)
        if a != b:
            violations.append(f"{path}: lite={a!r} full={b!r}")
    return violations


def assert_preset_parity() -> None:
    """Raise PresetParityError when the presets have drifted apart (law L12)."""
    violations = parity_violations(load_raw_preset("lite"), load_raw_preset("full"))
    if violations:
        raise PresetParityError(
            "lite.yaml and full.yaml differ outside PRESET_DIFF_ALLOWLIST:\n  "
            + "\n  ".join(violations)
        )
