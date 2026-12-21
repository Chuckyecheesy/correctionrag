"""Canonical data contracts (spec.md §5). Do not define schemas anywhere else.

Every model here is the single source for both the prompt's schema block and Ollama's
``format=`` argument, so a contract change cannot drift from the decoder grammar.

No ML imports: this module must be importable with nothing but pydantic installed.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Reject unknown keys. A hallucinated field is a schema violation, not a hint."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# --------------------------------------------------------------------------- ingestion


class Section(StrictModel):
    heading_path: list[str] = Field(default_factory=list)  # ["3. Results", "3.2 Revenue"]
    text: str
    order: int


class Document(StrictModel):
    doc_id: str  # "d_" + sha1(bytes)[:12]
    title: str
    source_path: str
    sections: list[Section]
    source_url: str | None = None  # final http(s) URL of a saved page snapshot
    requested_url: str | None = None  # URL the operator asked to ingest
    previous_source_urls: list[str] = Field(default_factory=list)  # old redirect targets
    removed: bool = False  # True when a URL refresh returned 404/410 (stale chunks go)
    unchanged: bool = False  # True when a URL refresh kept the snapshot (skip re-embed)


class ParentChunk(StrictModel):
    parent_id: str = Field(pattern=r"^p_[0-9a-f]{12}$")
    doc_id: str
    title: str
    heading_path: list[str]
    text: str  # ~1000 tokens, never crosses a section boundary
    token_count: int
    ordinal: int
    source_url: str | None = None  # copied from Document; rendered as the Sources link
    requested_url: str | None = None  # copied from Document; tracks the source URL


class ChildChunk(StrictModel):
    child_id: str = Field(pattern=r"^c_[0-9a-f]{12}$")
    parent_id: str = Field(pattern=r"^p_[0-9a-f]{12}$")
    doc_id: str
    text: str  # ~200 tokens, fully contained in its parent
    token_count: int
    ordinal: int


# -------------------------------------------------------------------------- retrieval


class ScoredChild(StrictModel):
    child_id: str
    parent_id: str
    text: str
    rrf_score: float = 0.0  # fusion rank score, telemetry only
    rerank_score: float = Field(ge=0.0, le=1.0)  # sigmoid(cross-encoder logit), applied once


class RetrievalResult(StrictModel):
    top_score: float = Field(ge=0.0, le=1.0)
    candidates: list[ScoredChild]  # top 25 after RRF, before windowing
    selected_parent_ids: list[str] = Field(default_factory=list)
    parents: list[ParentChunk] = Field(default_factory=list)
    band: Literal["HARD_LOW", "MID", "HIGH"]  # <0.45 / [0.45,0.75) / >=0.75


# ------------------------------------------------------------------------- PEI drafting


class Evidence(StrictModel):
    parent_id: str = Field(pattern=r"^p_[0-9a-f]{12}$")
    exact_quote: str = Field(min_length=24, max_length=600)


class AtomicClaim(StrictModel):
    claim_id: str = Field(pattern=r"^c[0-9]{2}$")
    point: str = Field(min_length=12, max_length=400)
    # Exactly one contiguous span (MAX_EVIDENCE_PER_CLAIM): one claim is one assertion
    # proved by one quote, and Gate B encodes that quote plus the point into a single
    # 512-position window (spec.md §11.3). Two quotes need two claims, not a wider premise.
    evidence: Annotated[list[Evidence], Field(min_length=1, max_length=1)]
    interpretation: str = Field(min_length=8, max_length=320)

    @model_validator(mode="after")
    def _one_parent_per_claim(self) -> AtomicClaim:
        if len({e.parent_id for e in self.evidence}) != 1:
            raise ValueError("all evidence entries of a claim must share one parent_id")
        return self

    @property
    def parent_id(self) -> str:
        return self.evidence[0].parent_id

    @property
    def quote(self) -> str:
        return self.evidence[0].exact_quote


class PEIDraftOutput(StrictModel):
    claims: Annotated[list[AtomicClaim], Field(max_length=6)]
    unanswerable_aspects: Annotated[list[str], Field(max_length=6)] = Field(
        default_factory=list
    )


class ClaimFingerprint(StrictModel):
    """Engine-side identity, assigned after Gate A. Never model-authored."""

    claim_id: str
    parent_id: str
    digest: str = Field(pattern=r"^[0-9a-f]{12}$")  # sha1(parent_id|squash(point).lower())[:12]


class SchemaCode(StrEnum):
    """Draft-parse failure codes (spec.md §10.2). Distinct from GateACode: these never
    reach a verification gate — the claim is repaired or dropped before Gate A runs."""

    ENVELOPE_UNPARSEABLE = "ENVELOPE_UNPARSEABLE"
    CLAIM_SCHEMA_INVALID = "CLAIM_SCHEMA_INVALID"
    FIELD_OVERLENGTH = "FIELD_OVERLENGTH"
    FIELD_OVERLENGTH_QUALIFIER = "FIELD_OVERLENGTH_QUALIFIER"
    FIELD_OVERLENGTH_FRAGMENT = "FIELD_OVERLENGTH_FRAGMENT"
    CLAIM_LIMIT_EXCEEDED = "CLAIM_LIMIT_EXCEEDED"
    DUPLICATE_CLAIM_ID = "DUPLICATE_CLAIM_ID"
    PARENT_NOT_SELECTED = "PARENT_NOT_SELECTED"
    EMPTY_DRAFT = "EMPTY_DRAFT"


class RawDraftOutput(BaseModel):
    """Stage-1 envelope for one drafter response (spec.md §10.2, stage 1).

    Deliberately permissive: ``claims`` is ``list[Any]`` so that a single non-object
    element becomes one claim-level packet instead of failing the whole payload. This is
    the only documented exception to the no-``Any`` rule, and this type never enters
    ``RAGState`` — only the coerced ``PEIDraftOutput`` does.
    """

    model_config = ConfigDict(extra="ignore")
    claims: list[Any] = Field(default_factory=list)
    unanswerable_aspects: list[str] = Field(default_factory=list)


class FieldTruncation(StrictModel):
    """A length repair actually applied to a claim field (spec.md §10.2.1)."""

    claim_id: str
    field: Literal["point", "interpretation"]
    original_chars: int = Field(ge=1)
    kept_chars: int = Field(ge=1)


# ------------------------------------------------------------------------ query rewrite


class QueryRewriteOutput(StrictModel):
    queries: Annotated[list[str], Field(min_length=1, max_length=3)]
    strategy: Literal[
        "verbatim",
        "acronym_expansion",
        "synonym_expansion",
        "decomposition",
        "entity_normalization",
    ]
    key_terms: Annotated[list[str], Field(max_length=8)] = Field(default_factory=list)

    @model_validator(mode="after")
    def _bounded_queries(self) -> QueryRewriteOutput:
        for query in self.queries:
            if len(query) > 200 or "\n" in query:
                raise ValueError("each rewritten query must be one line, <=200 chars")
        if len({query.casefold() for query in self.queries}) != len(self.queries):
            raise ValueError("rewritten queries must be distinct")
        return self


# --------------------------------------------------------------------------- gate results


class GateACode(StrEnum):
    QUOTE_TOO_SHORT = "QUOTE_TOO_SHORT"
    QUOTE_TOO_LONG = "QUOTE_TOO_LONG"
    QUOTE_NOT_FOUND = "QUOTE_NOT_FOUND"
    EVIDENCE_PARENT_MISMATCH = "EVIDENCE_PARENT_MISMATCH"
    FACT_PARITY_MISMATCH = "FACT_PARITY_MISMATCH"
    POINT_INVALID = "POINT_INVALID"


class GateAFailure(StrictModel):
    code: GateACode
    detail: str = Field(max_length=400)
    missing_atoms: list[str] = Field(default_factory=list)  # e.g. ["12%", "2021", "Berlin"]


class GateAResult(StrictModel):
    claim_id: str
    passed: bool
    quote_match: Literal["EXACT", "FUZZY", "NONE"]
    partial_ratio: float = Field(ge=0.0, le=100.0)
    negation_flag: bool = False
    negation_hits: list[str] = Field(default_factory=list)
    failures: list[GateAFailure] = Field(default_factory=list)
    evidence_missing: bool = False  # True -> retrieval might help; False -> wording problem


class GateBResult(StrictModel):
    claim_id: str
    passed: bool
    entailment: float = Field(ge=0.0, le=1.0)
    neutral: float = Field(ge=0.0, le=1.0)
    contradiction: float = Field(ge=0.0, le=1.0)
    code: Literal[
        "PASS", "NLI_NOT_ENTAILED", "NLI_CONTRADICTED", "NLI_INPUT_TOO_LONG"
    ] = "PASS"
    model_tag: str


class FlawCategory(StrEnum):
    NONE = "NONE"
    NEGATION_FLIP = "NEGATION_FLIP"
    CONTEXT_OMISSION = "CONTEXT_OMISSION"
    CAUSAL_LEAP = "CAUSAL_LEAP"
    SCOPE_OVERREACH = "SCOPE_OVERREACH"
    UNSUPPORTED_INTERPRETATION = "UNSUPPORTED_INTERPRETATION"
    QUOTE_MISREAD = "QUOTE_MISREAD"
    CRITIC_ERROR = "CRITIC_ERROR"  # engine-injected only; the model is told never to emit it


class CriticVerdict(StrictModel):
    status: Literal["PASS", "FAIL"]
    flaw_category: FlawCategory
    critique: str = Field(max_length=300)

    @model_validator(mode="after")
    def _status_category_consistency(self) -> CriticVerdict:
        if self.status == "PASS" and self.flaw_category is not FlawCategory.NONE:
            raise ValueError("PASS requires flaw_category=NONE")
        if self.status == "FAIL" and self.flaw_category is FlawCategory.NONE:
            raise ValueError("FAIL requires a specific flaw_category")
        return self


class FailurePacket(StrictModel):
    """Everything the drafter needs to repair one claim. Never contains the answer.

    ``repairable=False`` marks a drop that another draft cannot fix — a truncation already
    applied, a cap, a duplicate. Such packets are recorded for audit but excluded from
    retry routing (spec.md §12.2); they are promoted back to blocking when nothing
    survived the attempt, so ``retry_count`` stays a truthful account of attempts.
    """

    claim_id: str
    origin: Literal["A", "B", "C", "SCHEMA"]
    code: str
    detail: str = Field(max_length=400)
    evidence_missing: bool = False
    repairable: bool = True
    repair_hint: str = Field(max_length=300)


class DraftParseResult(StrictModel):
    """Outcome of ``parse_draft`` (spec.md §10.2). Envelope failure is the only case
    where ``draft`` is None; otherwise ``draft`` holds the claims that survived."""

    draft: PEIDraftOutput | None = None
    packets: list[FailurePacket] = Field(default_factory=list)
    truncations: list[FieldTruncation] = Field(default_factory=list)
    raw_claim_count: int = 0
    accepted_claim_count: int = 0

    @property
    def envelope_ok(self) -> bool:
        return self.draft is not None

    @property
    def dropped_claim_count(self) -> int:
        return self.raw_claim_count - self.accepted_claim_count


# ------------------------------------------------------------------------ verification


class VerificationOutcome(StrictModel):
    locked: list[AtomicClaim] = Field(default_factory=list)
    failed: list[AtomicClaim] = Field(default_factory=list)
    gate_a: list[GateAResult] = Field(default_factory=list)
    gate_b: list[GateBResult] = Field(default_factory=list)
    gate_c: list[CriticVerdict] = Field(default_factory=list)
    packets: list[FailurePacket] = Field(default_factory=list)
    claims_drafted: int = 0
    claims_passed_a: int = 0
    claims_passed_b: int = 0
    gate_a_ms: float = 0.0
    gate_b_ms: float = 0.0
    gate_c_ms: float = 0.0


# ------------------------------------------------------------------------- output + trace


class ExitReason(StrEnum):
    VERIFIED = "VERIFIED"
    PARTIAL_VERIFIED = "PARTIAL_VERIFIED"
    INSUFFICIENT_RETRIEVAL = "INSUFFICIENT_RETRIEVAL"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"


class TraceEvent(StrictModel):
    node: str
    action: str
    detail: dict[str, float | int | str | bool] = Field(default_factory=dict)
    elapsed_ms: float = 0.0


class Telemetry(StrictModel):
    llm_calls: int = 0
    prompt_tokens_est: int = 0
    completion_tokens_est: int = 0
    gate_a_ms: float = 0.0
    gate_b_ms: float = 0.0
    gate_c_ms: float = 0.0
    retrieval_ms: float = 0.0
    total_ms: float = 0.0
