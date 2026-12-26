"""Protocol constants (spec.md Appendix A).

Non-tunable values only: lexicons, character limits, and the numbers that define the
product. Tunable thresholds live in ``config/*.yaml`` and must stay identical across
presets; ``tests/unit/test_config_parity.py::test_constants_match_config`` asserts that
the two agree, so this module is safe to read as the single-screen summary of the design.

Do not import torch, transformers or qdrant here. ``config.py`` and ``models.py`` depend
on this module transitively and the contract suite must run without the ML stack.
"""

from __future__ import annotations

import re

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
# 600 + MAX_POINT_CHARS (400) = 1000 characters, which fits the 512-position NLI window at
# the pessimistic floor of NLI_WINDOW_CHARS_PER_TOKEN (500 + 3 specials = 503). The old
# 1200 could not fit, and Gate B then scored a premise that had been truncated.
MAX_QUOTE_CHARS = 600
# One claim is one atomic assertion proved by one contiguous span. The bound is part of the
# Gate B window proof, not a style choice: two 600-char quotes plus a 400-char point is
# ~800 tokens and cannot fit a 512-position model (§11.3).
MAX_EVIDENCE_PER_CLAIM = 1
QUOTE_PARTIAL_RATIO_MIN = 98.0

# --- Gate A: atom extraction (spec.md §11.2 A4) ------------------------------------
# Numbers, then years, then capitalised entity tokens. A year is a bare four-digit number
# tagged YEAR; the tag only changes how `missing_atoms` reads, never the comparison rule.
NUMBER_RE = re.compile(
    r"(?<![\w.])"
    r"(?P<sign>[+-])?"
    r"(?P<value>\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.(?P<frac>\d+))?"
    r"\s*"
    r"(?P<unit>%|percent(?:age)?|billion|bn|million|mn|thousand)?",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"(?<![\w.])(?:1[89]\d{2}|2[01]\d{2})(?![\w.])")
ENTITY_TOKEN_RE = re.compile(r"(?<!\w)[A-Z][A-Za-z0-9]*(?:[.'-][A-Za-z0-9]+)*")
CONNECTORS: frozenset[str] = frozenset(
    {"of", "the", "and", "for", "de", "van", "von", "&"}
)
# Sentence-initial words that are capitalised but not entities. Comparison is casefolded,
# so this list is lowercase. Presence in the parent is still required for every other
# capitalised token.
COMMON_SENTENCE_WORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "according", "across", "after", "again", "against",
        "all", "almost", "along", "already", "also", "although", "always", "among",
        "an", "and", "another", "any", "anyone", "anything", "anywhere", "apparently",
        "approximately", "arguably", "around", "as", "at", "because", "before", "behind",
        "below", "beneath", "beside", "besides", "between", "beyond", "both", "briefly",
        "but", "by", "certain", "certainly", "clearly", "consequently", "conversely",
        "currently", "despite", "different", "down", "during", "each", "either", "else",
        "entirely", "especially", "even", "eventually", "ever", "every", "everyone",
        "everything", "everywhere", "exactly", "except", "far", "few", "finally", "first",
        "following", "for", "four", "from", "fully", "furthermore", "generally", "given",
        "half", "he", "hence", "her", "here", "his", "how", "however", "i", "if",
        "importantly", "in", "increasingly", "instead", "into", "it", "its", "just",
        "largely", "last", "later", "least", "less", "likely", "likewise", "mainly",
        "many", "maybe", "meanwhile", "more", "moreover", "most", "mostly", "much", "my",
        "near", "nearly", "neither", "nevertheless", "never", "next", "no", "nobody",
        "none", "nonetheless", "not", "nothing", "notably", "now", "nowhere", "numerous",
        "obviously", "of", "off", "often", "on", "once", "one", "only", "onto", "or",
        "other", "otherwise", "our", "out", "over", "overall", "partly", "perhaps",
        "particularly", "per", "possibly", "presumably", "previously", "probably", "quite",
        "rarely", "rather", "recently", "regarding", "relatively", "roughly", "same",
        "second", "seldom", "several", "she", "shortly", "significantly", "similar",
        "similarly", "since", "slightly", "so", "some", "somebody", "someone", "something",
        "sometimes", "somewhat", "somewhere", "soon", "specifically", "still", "such",
        "surprisingly", "than", "that", "the", "their", "them", "then", "there", "therefore",
        "these", "they", "third", "this", "those", "though", "three", "through",
        "throughout", "thus", "till", "to", "today", "tomorrow", "too", "toward",
        "towards", "true", "twice", "two", "typically", "ultimately", "under", "unless",
        "unlikely", "until", "up", "upon", "us", "usually", "various", "very", "via",
        "we", "what", "when", "where", "whereas", "whether", "which", "while", "who",
        "whole", "whom", "whose", "why", "widely", "with", "within", "without", "yet",
        "you", "your",
        # Common sentence-initial words that FaithBench-style summaries capitalise.
        "accompanied", "brief", "eighty", "extends", "full", "initially", "key",
        "let", "mile", "notable", "prior", "provides", "rare", "separately",
        "summary", "tributes",
    }
)

# --- Gate B: NLI thresholds and window ---------------------------------------------
NLI_ENTAILMENT_MIN = 0.85
NLI_CONTRADICTION_MAX = 0.05
# Both checkpoints are 512-position models (DeBERTa-v3-large caps at 512, and
# models.nli.max_length is parity-locked across presets, so it cannot be raised per
# preset). Premise and hypothesis therefore share one window:
# [CLS] premise [SEP] hypothesis [SEP].
NLI_PAIR_SPECIAL_TOKENS = 3
# Design proof for MAX_QUOTE_CHARS: the largest legal pair must fit at this pessimistic
# char-per-token floor. Gate B still measures the real tokenizer before the forward pass.
NLI_WINDOW_CHARS_PER_TOKEN = 2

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

# Modality words and hedges. A point that drops one of these strengthens the source
# statement, so Gate B can fail NLI_NOT_ENTAILED and the retry packet names the missing
# term instead of asking for a blind rewrite (spec.md §11.3).
MODALITY_TERMS: tuple[str, ...] = (
    "may",
    "might",
    "can",
    "could",
    "should",
    "would",
    "usually",
    "often",
    "sometimes",
    "typically",
    "generally",
    "likely",
    "unlikely",
    "possibly",
    "probably",
    "apparently",
    "roughly",
    "approximately",
    "suggests",
    "suggest",
    "seems",
    "appears",
    "in some cases",
    "is associated with",
    "tend to",
    "tends to",
)

# --- Chunking ----------------------------------------------------------------------
PARENT_TOKENS = 1000
CHILD_TOKENS = 200
CHILD_OVERLAP = 40

# --- Prompt window guard (spec.md §3.2) ---------------------------------------------
# Ollama does not truncate at num_ctx. Its runner keeps the first num_keep tokens, drops
# the middle and keeps the tail, at num_ctx - (num_ctx - num_keep) / 2: about half the
# configured window. The request still returns HTTP 200 with done_reason=stop, so the only
# observable trace is the WARN line and a prompt_eval_count that stops at that limit.
OLLAMA_NUM_KEEP = 4
# Conservative floor. Not chars/4: dense JSON, numbers and non-Latin text sit nearer
# 2 chars/token, which is exactly how a "safe" prompt used to reach the runner too long.
PROMPT_CHARS_PER_TOKEN = 3
# Headroom for the chat template, tokenizer drift and the estimate itself.
PROMPT_SAFETY_TOKENS = 256

# --- Assembly ----------------------------------------------------------------------
HEADING_PREFIX = "## Verified answer"
EXACT_MARK = ""
FUZZY_MARK = " (≈ paraphrase)"
