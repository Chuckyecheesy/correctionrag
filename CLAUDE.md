# CLAUDE.md — Operating manual for the PEI Verified RAG Engine

This file is for AI coding assistants and new contributors. It states what the project
is, how to run it, where things live, and which invariants must not be broken. The full
design rationale lives in `spec.md`; the condensed always-on rule set lives in
`.cursorrules`. If the three ever disagree, `spec.md` wins and the other two are bugs.

---

## 1. What this project is

An open-source, fully local RAG engine for open-weight models. It answers questions over
a private corpus by emitting only **atomic PEI claims** — Point, Evidence (a verbatim
quote plus its `parent_id`), Interpretation (analyzes how or why the evidence connects to
the point, the "so what"; never a repeat of the point or a description of the evidence;
copying the source's numeric form) — and only after a three-layer neuro-symbolic funnel
proves each claim against the source text.

The design premise is uncomfortable but correct: an 8B model running at temperature 0
with a "do not hallucinate" instruction still hallucinates. Prompt engineering is not a
verification layer. So the model is allowed to be unreliable, and the funnel is what
guarantees the output:

| Gate | Module | Mechanism | Cost | Decides |
|---|---|---|---|---|
| A | `src/verification/deterministic.py` | Pure Python: verbatim substring, Decimal/entity parity, negation flag | < 5 ms | Is the quote real and are the facts identical? |
| B | `src/verification/nli_gate.py` | Local NLI classifier on `(quote, point)` | ~30 ms GPU / ~120 ms CPU | Does the quote entail the point? |
| C | `src/verification/critic_agent.py` | Ollama LLM judge, **different model family** | 1–30 s | Does the interpretation survive the full chunk? |

Generation is probabilistic; verification is not. Gate A and the Gate B threshold are
deterministic functions of text. Gate C is an LLM but its verdict is a constrained enum
plus a mandatory flaw category, and it never runs on claims A and B have not already
passed.

**Two consequences you will feel immediately:**

1. `lite` on CPU is slow (minutes per answer). It is a batch tool, not a chat toy.
2. The engine refuses more often than a plain RAG stack. That is the feature. The
   over-refusal rate is a tracked metric (`spec.md §18.4`) precisely so it cannot silently
   become the whole product.

---

## 2. Repository map

```
config/            lite.yaml (CPU, 8 GB) and full.yaml (GPU, 24 GB+) — same keys
src/constants.py   protocol constants: lexicons, regexes, non-tunable numbers
src/config.py      YAML -> AppConfig, fail-fast invariant checks
src/models.py      ALL data contracts (pydantic v2). Do not define schemas elsewhere.
src/state.py       RAGState for the LangGraph state machine
src/prompts/       query_rewriter.md (+ _user), pei_drafter.md (+ _user, _retry), critic_agent.md (+ _user) (PEP 292)
src/llm/           structured.py is the only place that calls Ollama
src/ingestion/     parse -> sections -> parents -> children -> embed -> index (plus ingest-time URL snapshot fetch)
src/retrieval/     RRF fusion, cross-encoder rerank, band classification
src/verification/  normalization, atoms, Gate A, Gate B, Gate C, funnel
src/graph/         build.py (wiring), nodes.py, routing.py (pure), assembly.py (no LLM)
tests/             unit (no models), integration (fake models, real graph)
benchmarks/        RAGTruth verifier-mode, FaithBench claim-agreement
```

Import roots are the top-level packages under `src/` (`from verification.deterministic
import gate_a`) because `spec.md` names paths like `src/verification/deterministic.py`.
Do not add a nesting level.

---

## 3. Commands

```bash
pip install -e ".[dev]"                      # install
python scripts/download_models.py --preset lite   # ollama pull + HF cache warm
pei-rag ingest ./data/raw --preset lite      # build both Qdrant collections
pei-rag ingest --url https://example.com/policy --preset lite  # fetch snapshot + ingest
pei-rag ask "What was Q3 revenue growth?" --preset lite
pei-rag ask "..." --preset lite --json       # full RAGTrace object
pei-rag eval --dataset ragtruth --limit 150  # verifier-mode metrics

pytest -m "not model"                        # CI suite (no models, no network)
pytest -m model                              # human-run, both presets, before release
pytest --benchmark-only                      # gate latency budgets
ruff check . && mypy --strict src
python scripts/check_config_parity.py        # must exit 0
python scripts/check_doc_sync.py             # constants vs spec/CLAUDE/.cursorrules
```

`data/qdrant/` and `data/raw/` are git-ignored. Never commit corpus content, model
artefacts, or benchmark outputs containing source text.

---

## 4. Invariants (violating one is a rejected change, not a style opinion)

1. **Gate A stays pure Python.** `rapidfuzz.fuzz.partial_ratio >= 98.0` on
   whitespace-normalised text, exact `Decimal` parity on extracted numbers, per-token
   presence for capitalised entities, ±200-char negation scan. No model, no embeddings, no
   network, no randomness, no locale dependence. It must run in under 5 ms for four
   claims.
2. **Gate B stays a classifier threshold.** `P(entailment) >= 0.85` and
   `P(contradiction) < 0.05`. Labels resolved from `config.id2label` by substring, never
   by index. A missing label raises at load; it never defaults to PASS.
3. **Gate C runs only after A and B.** Never call the critic to compensate for a
   deterministic failure. That hides Gate A bugs and doubles cost.
4. **Drafter and critic are different model families.** `qwen`/`granite` for `lite`,
   `gemma`/`qwen` for `full`. `build_graph` asserts it and raises
   `ModelFamilyCollision`. Same-family judgement creates correlated blind spots the funnel
   cannot see.
5. **Closed world.** Parametric memory is false. The only licensed content is the parent
   chunk. This is why retrieval quality is a verification concern, not a relevance
   nicety: weak evidence becomes `unanswerable_aspects`, never a plausible sentence. A URL
   source is fetched at ingest time and becomes a local snapshot; its `source_url` is only
   a clickable reference in Sources, never evidence by itself.
6. **Locked claims are immutable.** Verified claims are never re-sent for regeneration,
   never re-verified, never reworded. Retries merge `locked + new` by fingerprint
   (`sha1(parent_id|squash(point).lower())[:12]`), and the merge does not trust the model
   to have obeyed the "do not re-emit" instruction.
7. **Assembly is deterministic.** `src/graph/assembly.py` contains no LLM call. Adding
   "polish the answer" reintroduces the failure mode the project exists to remove.
8. **Every loop is bounded and tested.** `max_retries=2`, `max_confidence_rewrites=1`,
   `max_repair_retrievals=1`, `max_retrieval_passes=3`, `max_claims_per_draft=4`,
   `max_llm_calls=18`. Worst case is exactly 1 rewrite + 3 drafts + 12 critic calls;
   `test_graph_retry_budget` asserts the exact number, not an upper bound.
9. **Presets have parity.** `lite` and `full` differ only in device/dtype/threads/timeouts,
   model tags and families, `num_predict`, and batch sizes. Every threshold and limit is
   identical. Enforced by `scripts/check_config_parity.py`, not by review.
10. **Fail closed.** Unknown NLI label, NaN probability, malformed critic JSON, ambiguous
    gate state — all FAIL. There is no code path where uncertainty resolves to PASS.
11. **Draft parsing is per-claim, never all-or-nothing.** The envelope is validated once;
    each claim is then parsed independently. A malformed or over-length claim is dropped
    or truncated with a `FailurePacket` while its siblings continue — it must not discard
    the draft or burn a retry. Truncation only at a sentence boundary, only within
    `TRUNCATION_TOLERANCE_CHARS` (80), and never when the removed tail contains a
    qualifier (`except`, `unless`, `only`, `if`, …). Dropping "except" to fit a length
    limit manufactures exactly the fabrication the funnel exists to catch.

---

## 5. Ollama call contract

All structured generation goes through `src/llm/structured.py::structured_call`. Nothing
else may construct a `ChatOllama`.

```python
resp = chat.invoke(
    messages,
    format=Schema.model_json_schema(),
    think=False,
    keep_alive="30m",
    options={"temperature": 0.0, "seed": 42,
             "num_ctx": 16384, "num_predict": role_max_predict},
)
data = Schema.model_validate_json(resp.content)   # raises ValidationError (critic: CRITIC_ERROR)
```

- `format=` receives the pydantic JSON Schema (uses `$defs`/`$ref`; pass it unmodified).
  A string `"json"` is not equivalent and must not be substituted.
- `think=False` is mandatory. Thinking traces consume `num_predict`, break grammar-
  constrained JSON, and can leak reasoning into string fields.
- `num_ctx=16384` is mandatory. Ollama's default is 4096, and even an explicit `num_ctx`
  truncates above `num_ctx - (num_ctx - num_keep) / 2` — 8,194 of 16,384 tokens — keeping
  the first few tokens and the tail while dropping the middle. Silent: HTTP 200,
  `done_reason=stop`. This is the highest-severity silent failure in the stack.
- `num_predict`: 512 rewriter, 2048 drafter, 768 critic. On CPU this is the difference
  between a 40-second and a 4-minute request.
- The guard mirrors that limit: `src/llm/budget.py` raises `ContextBudgetExceeded` unless
  the prompt estimate (3 chars/token) fits `ollama_prompt_limit(num_ctx) - 256`, and
  rejects any response whose `prompt_eval_count` reaches `limit - 1` — the measured case
  reports 2,050 against a limit of 2,051 — and rejects a response with no
  `prompt_eval_count` at all: a missing field is not evidence that the prompt survived.
  Never rely on truncation.
- No retry loop in this layer. `SchemaViolation` becomes one `FailurePacket(origin="SCHEMA")`
  and consumes one graph retry. Hidden retries make the graph budget a fiction.

- **No torch model is resident while the drafter generates.** `graph.build.release_torch_models`
  clears the reranker and NLI caches before every draft; Gate B reloads the NLI afterwards,
  and a rewrite keeps the reranker because the next retrieval needs it. Both come back from
  process-wide caches, so the cost is a cold start. On an 8 GB host this is the difference
  between a slow answer and swap (`spec.md §3.3`).

Hosted APIs are forbidden in the request path. The only permitted request-path endpoint
is `http://127.0.0.1:11434`. Outside the request path, network calls are limited to
first-run Hugging Face model downloads and explicit user-supplied http(s) URLs fetched by
`pei-rag ingest --url` at ingest time (spec.md §8.4). A fetched page is stored as a local
snapshot with a `source_url` sidecar, and gates verify quotes against that snapshot.

---

## 6. Pydantic v2 rules

- All schemas live in `src/models.py`, inherit `StrictModel` (`extra="forbid"`), and are
  the single source for both the prompt's schema block and `format=`.
- Validators enforce cross-field truth, not decoration:
  - `CriticVerdict`: `PASS` ⇒ `flaw_category==NONE`; `FAIL` ⇒ any other category.
  - `AtomicClaim`: exactly one evidence entry (`MAX_EVIDENCE_PER_CLAIM = 1`, so Gate B
    sizes one quote plus the point); point 12–400 chars; interpretation 8–320 chars.
  - `QueryRewriteOutput`: 1–3 distinct single-line queries, ≤ 200 chars each.
- Length limits are enforced by **normalisation before validation**, not by rejecting the
  claim: `parse_draft` truncates or refuses per §10.2.1, so `AtomicClaim.model_validate`
  only ever sees in-range fields. The one documented `Any` is `RawDraftOutput.claims`
  (`list[Any]`), which is what lets a single non-object element become one packet instead
  of failing the payload; that envelope never enters `RAGState`.
- `RAGState` must remain JSON-serialisable (no `Any`, no arbitrary objects) so
  `MemorySaver` checkpoints and integration tests can compare serialised snapshots.
- Nodes return partial dicts; only `trace` carries a reducer (`operator.add`).
- Telemetry is measured, not estimated. `prompt_tokens_est` and `completion_tokens_est`
  hold the exact `prompt_eval_count` and `eval_count` from each Ollama response, summed by
  the node's `collect_usage` block. The `_ms` fields and `TraceEvent.elapsed_ms` are real
  monotonic `time.perf_counter` readings from `src/timing.py`. The token fields keep the
  `_est` suffix for wire compatibility;
  describe them as exact counts, not estimates.
- No hand-written JSON examples in prompts. A drifting example is a schema bug that no
  test can see.

---

## 7. Numbers that define the product

```
rerank_low 0.45        rerank_high 0.75      score_window 0.15
child_top_k 25         prefetch_k 50         max_parents 4          rrf_k 60
quote_partial_ratio 98.0   quote_min_chars 24   quote_max_chars 600
negation_window 200    nli_entailment_min 0.85   nli_contradiction_max 0.05
max_retries 2          max_confidence_rewrites 1   max_repair_retrievals 1
max_retrieval_passes 3
max_claims_per_draft 4 max_claims_per_parent 1    max_llm_calls 18
parent_tokens 1000     child_tokens 200      child_overlap 40
```

Routing, in one place so it is hard to misremember:

- Initial pass, `top_score < 0.45` → hard short-circuit, fallback string, **0 LLM calls**.
- Initial pass, `0.45 ≤ top_score < 0.75`, `rewrite_count == 0` → rewrite once, re-retrieve.
- `top_score ≥ 0.75`, or any post-rewrite/post-repair pass `≥ 0.45` → keep up to 4 chunks
  within `0.15` of `top_score`, dedupe by parent, expand to parent text, draft.
- Post-rewrite/post-repair `< 0.45` → assemble from locked claims if any, else fallback.

Changing any number here requires: a new test row, a matching change in `config/*.yaml`
(both presets), and an update to `spec.md` §6/§9 plus `.cursorrules`. All four or none.

---

## 8. TDD: the funnel is test-first

Do not touch a graph edge, a threshold, or a prompt before the failing test exists. These
cases are mandatory (`spec.md §19.1` has the full matrix with IDs):

| ID | Case | Assertion |
|---|---|---|
| A2 | Paraphrased quote | `QUOTE_NOT_FOUND`, `evidence_missing=True` |
| A4 | One-char drift in a long quote | `FUZZY`, ratio ≥ 98, accepted but flagged |
| A6 | Wrong percentage | `FACT_PARITY_MISMATCH`, `missing_atoms=["21%"]` |
| A9/A10 | `1,500`==`1500`, `12%`==`12 percent`, `0.12` != `12%` | parity, fail-closed on fraction/percent |
| A11 | Dropped "except" modifier | `negation_flag=True`, claim still passes A (flag only) |
| A12 | "however" 210 chars away | `negation_flag=False` (window respected) |
| B3 | Contradiction | `NLI_CONTRADICTED`, checked before entailment |
| B4 | Exact boundary 0.85 / 0.05 | passes at `>=`, fails at `0.8499` / `0.0501` |
| B5 | Shuffled `id2label` | correct mapping; missing label raises `ModelLabelError` |
| C1 | Correlation → causation | `FAIL`, `CAUSAL_LEAP` |
| C2 | "in mice" → "in patients" | `FAIL`, `SCOPE_OVERREACH` |
| C3/C4 | Negation flip / context omission | `FAIL`, `NEGATION_FLIP` / `CONTEXT_OMISSION` |
| C5 | PASS with non-NONE category | `CRITIC_ERROR`, claim fails closed |
| C7 | Interpretation repeats the point or describes the evidence | `FAIL`, `UNSUPPORTED_INTERPRETATION`, no critic call |
| R1 | Out-of-scope short-circuit | fallback with `llm_calls == 0` |
| R2/R3 | MID band rewrite once; post-rewrite floor | counts and exit reason |
| G1 | `max_retries=2` termination | exactly 3 drafts, `retry_count==2`, one assembly |
| G2 | Locked claims immutable | byte-identical across retries |
| G3/G4 | C-flaw never re-retrieves; A-gap re-retrieves once | `repair_retrievals` |
| G5 | Worst-case call count | `llm_calls == 1 + 3 + 12` |
| P1/P2/P3 | Parity, family collision, single sigmoid | raise / monotone / `p(2.0) > 0.85` |
| D1 | One over-length point, 3 sound siblings | siblings verified, point truncated, `retry_count` unchanged |
| D2/D3 | Tail drops a qualifier / no sentence boundary | `FIELD_OVERLENGTH_QUALIFIER` / `FIELD_OVERLENGTH_FRAGMENT`, repairable |
| D4 | Point far over the cap (900 chars) | `FIELD_OVERLENGTH`, no truncation attempted |
| D5 | Malformed claim among sound ones | 2 verified, 1 `CLAIM_SCHEMA_INVALID`, exactly one retry |
| D6–D9 | All malformed / unselected parent / empty draft ± aspects | retry bounds hold; honest refusal does not retry |

Test discipline:

- Unit tests: no model loading, no network, no Qdrant. `FakeNli`, `FakeCritic`, `respx`.
- Integration tests: real `StateGraph`, fake models, temp Qdrant, 3-document fixture corpus.
- Never skip a gate edge case, never loosen an assertion, never add `# noqa` /
  `# type: ignore` to silence an invariant.
- Fixing a bug means adding the regression row that would have caught it.
- Model-dependent checks are `@pytest.mark.model` and are run by a human on both presets
  before release. Exact-output diffing of local LLM text is banned: it is flaky and
  teaches the team to ignore red.

---

## 9. Prompt editing

`src/prompts/*.md` are PEP 292 templates rendered with
`string.Template(...).substitute(mapping)` — `$query`, `$schema`, `$max_claims`. Never
`str.format`: the bodies contain literal JSON braces.

Each prompt carries a load-bearing law. Removing it is a product change:

- **query_rewriter** — never answers, never adds facts, preserves entities/numbers
  verbatim, 1–3 queries, 200 chars each. It deliberately cannot see full parent text; a
  rewriter that can read the answer writes queries containing it and destroys the meaning
  of the 0.45 gate.
- **pei_drafter** — closed-world law, atomicity law (including: `point` keeps the quote's
  modality words such as "usually", "may", "likely"; never strengthen a hedge), evidence
  law (verbatim quote, one parent per claim, 24–600 chars), number law (copy the source's
  numeric form, never compute), interpretation law (name what the quote says and connect
  it to the point, analyze how or why the evidence connects to it, the "so what"; never
  repeat the point or describe the evidence; copy the source's numeric form; preserve
  modality/negation/exception, no new atoms; for a rule or requirement point, states
  what the rule means in practice; includes prose wording examples of the required
  shape). A retry that repairs an interpretation keeps the point and quote unchanged.
- **critic_agent** — default verdict FAIL, full flaw-category taxonomy, `PASS` must carry
  `NONE`, critique ≤ 300 chars naming the defective phrase and the qualifying chunk text.
  `UNSUPPORTED_INTERPRETATION` covers unsupported additions, an interpretation that
  repeats the point, and one that describes the evidence instead of analyzing the link.
  Gate C also rejects an attribution opener ("The report states ..."), a trailing
  attribution ("as the evidence states"), or a copied point deterministically before any
  critic call. A Gate B packet names any modality term the point dropped from the quote.

Evidence is always fenced and declared data:

```
<<<EVIDENCE parent_id="p_xxxxxxxxxxxx" doc="..." section="...">>>
verbatim text
<<<END parent_id="p_xxxxxxxxxxxx">>>
```

Prompt injection is mitigated structurally, not by a classifier: injected text cannot
produce a verbatim quote that entails its own conclusion, so it cannot pass A and B. This
is another reason the gates must never become model judgement.

Failure triage (spec §12.5) is retrieval-first. When Gate A or Gate B (Evidence) rejects a
claim while the answer still sounds right, do not start by editing prompts. If the parent
chunk that holds the answer is missing from `RetrievalResult.parents`, the failure is
retrieval: measure Recall@K on the golden queries and fix retrieval before touching any
prompt or gate threshold. If the right parent is in context but the quote is not verbatim,
spans the wrong sentence, or drops a qualifier, tighten chunking (keep the supporting
sentence and its qualifier in one child) or the drafter's citation requirement. Edit
prompt wording only after those two steps are shown healthy.

---

## 10. Failure behaviour

| Situation | Exit reason | User sees |
|---|---|---|
| All claims verified | `VERIFIED` | Answer, no disclaimer |
| Some verified, retries exhausted | `PARTIAL_VERIFIED` | Answer + partial-coverage disclaimer |
| None verified after 3 drafts | `VERIFICATION_FAILED` | `Insufficient verified evidence in the sources` |
| Initial `top_score < 0.45` | `INSUFFICIENT_RETRIEVAL` | Same string, 0 LLM calls |
| Critic/drafter down | `MODEL_UNAVAILABLE` | Locked-claim answer, or the same string |
| Circuit breaker | `BUDGET_EXHAUSTED` | Locked-claim answer, or the same string |

The fallback string is exact and unmodified. Diagnostics belong in `exit_reason` and the
`RAGTrace` JSON, never in the answer text.

---

## 11. Benchmarks

- **RAGTruth verifier mode** (primary): annotated spans become claims; measure
  hallucination recall ≥ 0.80 and true-claim acceptance ≥ 0.75. `implicit_true` spans are
  reported separately and excluded — a closed-world verifier *should* reject a true
  statement the context does not contain.
- **RAGTruth end-to-end** (secondary, n=150/task): run the engine, human-audit every
  emitted claim, report UCR ≤ 2% and coverage. `pei-rag eval --dataset ragtruth_e2e`
  scores the audited JSONL; missing audit labels fail validation.
- **Answerability**: `pei-rag eval --dataset answerability` runs answerable questions
  with expected facts and reports coverage, over-refusal ≤ 10% (hard fail > 20%),
  expected-fact recall and useful-answer rate.
- **FaithBench**: claim-level agreement, Cohen's κ ≥ 0.60, because the label distribution
  is skewed and raw accuracy flatters everything.
- Gate budgets: A p99 ≤ 5 ms, B p99 ≤ 50 ms (`full`) / 150 ms (`lite`).

A release note must report measured values for the preset actually run. Never state a
target as achieved, never quote a number from a different preset, and never report UCR
without over-refusal alongside it — refusing more "improves" UCR and destroys the product.

---

## 12. Anti-patterns that have been explicitly rejected

- "Let the critic also check the quote, so Gate A can be simpler." No. Deterministic first.
- "Use the same 8B model for drafting and critique to save VRAM." No. Correlated errors.
- "Ask the model for a confidence score and threshold it." No. Self-reported confidence is
  not evidence and is systematically miscalibrated on small models.
- "Summarise the locked claims with the model for readability." No. Assembly is
  deterministic.
- "Add a `temperature=0.2` for more natural prose." No. Every structured call is 0.0.
- "Drop `num_ctx` to speed up CPU inference." No. It silently truncates the system prompt.
- "Fuzzy-match the quote with embeddings." No. Gate A is a substring proof.
- "Skip Gate C when Gate B is above 0.95." No. B checks entailment of the point; C checks
  the interpretation against full context. They catch different failures.
- "Return an empty answer on failure." No. The exact fallback string, always.
- "Loosen `nli_entailment_min` to 0.80 for the full preset." No. Preset parity forbids it.

---

## 13. Definition of done

A change is complete only when all of these hold:

1. `make check` green; it enforces ≥ 90% coverage on `src/verification/` and `src/graph/`,
   with the Gate A timing test outside coverage tracing. Release requires ≥ 90% coverage
   on `src/verification/` and `src/graph/routing.py`.
2. `ruff check .` and `mypy --strict src` clean.
3. `python scripts/check_config_parity.py` and `python scripts/check_doc_sync.py` exit 0.
4. Any threshold or limit you touched is updated in `config/lite.yaml`,
   `config/full.yaml`, `src/constants.py`, `spec.md` and `.cursorrules` — consistently.
5. Any new failure mode has a `FailurePacket` code, a row in the degradation matrix
   (`spec.md §12.4`), and a test.
6. Any prompt change is justified by a gate-level property, not by preferred prose.
7. Nothing in the request path reaches the network except Ollama on loopback.
