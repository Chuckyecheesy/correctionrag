"""Protocol constants (spec.md Appendix A).

Non-tunable values only: lexicons, character limits, and the numbers that define the
product. Tunable thresholds live in ``config/*.yaml`` and must stay identical across
presets; ``tests/unit/test_config_parity.py::test_constants_match_config`` asserts that
the two agree, so this module is safe to read as the single-screen summary of the design.

Do not import torch, transformers or qdrant here. ``config.py`` and ``models.py`` depend
on this module transitively and the contract suite must run without the ML stack.
"""

from __future__ import annotations

# The exact, unmodified refusal string. Diagnostics live in ``exit_reason`` and the
# RAGTrace, never in user-visible text (spec.md §12.3).
FALLBACK_TEXT = "Insufficient verified evidence in the sources"

# --- Gate A: negation scan ---------------------------------------------------------
# A hit only sets negation_flag; it never fails a claim on its own (spec.md §11.2 A5).
NEGATION_TERMS: tuple[str, ...] = (
    "not",
    "never",
    "except",
    "unless",
    "however",
    "although",
    "contrary",
    "excluding",
    "prior to",
    "no longer",
)
NEGATION_WINDOW_CHARS = 200

# --- Gate A: quote proof -----------------------------------------------------------
MIN_QUOTE_CHARS = 24
MAX_QUOTE_CHARS = 1200
QUOTE_PARTIAL_RATIO_MIN = 98.0

# --- Gate B: NLI thresholds --------------------------------------------------------
NLI_ENTAILMENT_MIN = 0.85
NLI_CONTRADICTION_MAX = 0.05

# --- Retrieval bands and window ----------------------------------------------------
RERANK_LOW = 0.45
RERANK_HIGH = 0.75
SCORE_WINDOW = 0.15
MAX_PARENTS = 4
CHILD_TOP_K = 25
PREFETCH_K = 50
RRF_K = 60

# --- Bounds on every loop ----------------------------------------------------------
MAX_RETRIES = 2
MAX_CONFIDENCE_REWRITES = 1
MAX_REPAIR_RETRIEVALS = 1
MAX_RETRIEVAL_PASSES = 3
MAX_CLAIMS_PER_DRAFT = 4
MAX_CLAIMS_PER_PARENT = 1
MAX_LLM_CALLS = 18

# --- Draft-parse limits (spec.md §10.2.1) ------------------------------------------
MIN_POINT_CHARS = 12
MAX_POINT_CHARS = 400
MIN_INTERPRETATION_CHARS = 8
MAX_INTERPRETATION_CHARS = 320
TRUNCATION_TOLERANCE_CHARS = 80
SENTENCE_TERMINATORS = ".!?;"
# Truncation is refused when the removed tail contains any of these: removing a
# qualifier changes truth conditions, which is the failure the funnel exists to prevent.
TRUNCATION_QUALIFIERS: tuple[str, ...] = (
    "not",
    "never",
    "except",
    "unless",
    "however",
    "although",
    "contrary",
    "excluding",
    "prior to",
    "no longer",
    "only",
    "if",
    "when",
    "without",
    "other than",
    "rather than",
)

# --- Chunking ----------------------------------------------------------------------
PARENT_TOKENS = 1000
CHILD_TOKENS = 200
CHILD_OVERLAP = 40

# --- Assembly ----------------------------------------------------------------------
HEADING_PREFIX = "## Verified answer"
EXACT_MARK = ""
FUZZY_MARK = " (≈ paraphrase)"
