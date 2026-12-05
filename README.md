# PEI-RAG

**Verified retrieval for open-weight models, running entirely on your machine.**

Every sentence that reaches the user has been checked against the source text three
times: a verbatim quote proof, an entailment classifier, and an adversarial critique. A
claim that fails any layer is dropped, not softened. When nothing survives, the engine
says so.

No hosted APIs. No telemetry. Corpus, index and models stay on disk.

---

## Why not just prompt the model better

An 8B model at `temperature=0` with a "do not hallucinate" instruction still hallucinates.
Prompt engineering is not a verification layer, so this project does not treat it as one.
Generation is allowed to be unreliable. The funnel is what makes the output trustworthy:

| Gate | Module | Mechanism | Cost | Decides |
|---|---|---|---|---|
| **A** | `src/verification/deterministic.py` | Pure Python: verbatim substring, `Decimal`/entity parity, negation flag | < 5 ms | Is the quote real, and are the facts identical? |
| **B** | `src/verification/nli_gate.py` | Local NLI classifier on `(quote, point)` | ~30 ms GPU / ~120 ms CPU | Does the quote entail the claim? |
| **C** | `src/verification/critic_agent.py` | Ollama judge from a **different model family** | 1–30 s | Does the interpretation survive the full chunk? |

Gate C never runs until A and B have passed. Gate A is a substring proof, not a
similarity score. Gate B is a classifier threshold (`P(entailment) >= 0.85`,
`P(contradiction) < 0.05`), not a judgement call.

Two consequences worth knowing before you install it:

1. `lite` on CPU takes minutes per answer. This is a batch tool, not a chat toy.
2. It refuses more often than a plain RAG stack. That refusal is the product. Over-refusal
   is a tracked metric precisely so it cannot quietly become the whole product.

---

## Project status

**Alpha, and honest about it.** The design is complete and frozen in [`spec.md`](spec.md);
the implementation is landing in gate order.

| Area | State |
|---|---|
| Specification, operating manual, invariant checklist | ✅ complete (`spec.md`, `CLAUDE.md`, `.cursorrules`) |
| Data contracts (pydantic v2), constants, config loading | ✅ complete (`src/models.py`, `src/constants.py`, `src/config.py`) |
| Preset parity gate + test suite | ✅ complete (`scripts/check_config_parity.py`, 22 tests) |
| Ingestion, retrieval, gates A/B/C, graph, LLM layer, CLI | 🚧 not implemented yet |

Nothing in the 🚧 rows is stubbed. The sections are specified, not faked — see the
roadmap in [`spec.md §4`](spec.md) and the contract list in `spec.md §5`. Contributions
that implement a specified section are the most useful thing you can send.

---

## Quickstart

Two install tracks, because the contracts and parity suite deliberately do not need torch.

**Contracts and config only** (fast, no models, no network):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install pydantic PyYAML pytest
python scripts/check_config_parity.py   # must exit 0
python scripts/check_doc_sync.py        # spec/CLAUDE/.cursorrules vs constants
pytest -m "not model"                   # CI suite
```

**Full development environment** (~3 GB of wheels for torch):

```bash
pip install -e ".[dev]"
make check        # parity + lint + strict types + tests
```

**Once the runtime lands** (`src/cli.py`, gates, graph):

```bash
python scripts/download_models.py --preset lite    # ollama pulls + HF cache warm
pei-rag ingest ./data/raw --preset lite            # build both Qdrant collections
pei-rag ask "What was Q3 revenue growth?" --preset lite
pei-rag ask "..." --preset lite --json             # full RAGTrace object
pei-rag eval --dataset ragtruth --limit 150        # verifier-mode metrics
```

`data/raw/` and `data/qdrant/` are git-ignored. Corpus content, model artefacts and
benchmark outputs containing source text never enter the repository.

---

## Presets

Both presets are the same engine with different hardware budgets. Every threshold and
limit is identical between them — enforced by `scripts/check_config_parity.py`, not by
review. Only device, dtype, threads, timeouts, model tags and `num_predict` may differ.

| | `lite` | `full` |
|---|---|---|
| Target hardware | CPU, 8 GB RAM | GPU, 24 GB+ VRAM |
| Drafter | `qwen3:1.7b` | `gemma4:26b-a4b-it-q4_K_M` |
| Critic (different family) | `granite3.3:2b` | `qwen3.6:35b-a3b` |
| Reranker | `BAAI/bge-reranker-v2-m3` (sigmoid, bf16) | `BAAI/bge-reranker-v2-m3` |
| NLI | `tasksource/ModernBERT-base-nli` | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| Feel | minutes per answer | seconds per answer |

---

## Routing, in one place

- Initial pass, `top_score < 0.45` → hard short-circuit, fallback string, **0 LLM calls**.
- Initial pass, `0.45 ≤ top_score < 0.75`, no rewrite yet → rewrite the query once, re-retrieve.
- `top_score ≥ 0.75`, or any post-rewrite pass `≥ 0.45` → keep up to 4 chunks within `0.15`
  of the top score, expand to parent text, draft.
- Post-rewrite `< 0.45` → assemble from already-verified claims, else fallback.

Retries are bounded: `max_retries=2`, `max_confidence_rewrites=1`, `max_claims_per_draft=4`,
`max_llm_calls=18`. Worst case is exactly 1 rewrite + 3 drafts + 12 critic calls, and a test
asserts that exact number rather than an upper bound.

---

## What a claim looks like

A claim is atomic: one point, one verbatim quote from one parent chunk, one interpretation.

```
point          Q3 revenue grew 21% year over year.
evidence       "Revenue for the third quarter reached $4.2 billion, up 21% from
                $3.5 billion a year earlier."        [p_7f3a91c02e4d]
interpretation Growth accelerated compared with the prior quarter's 12% pace.
```

Then the funnel runs:

| Layer | Verdict |
|---|---|
| A — quote present verbatim, `21%`/`$4.2 billion` atoms match | pass, `FUZZY` false |
| B — `P(entailment)=0.96`, `P(contradiction)=0.02` | pass |
| C — interpretation stays inside the chunk's scope | `PASS`, `NONE` |

Change the point to "grew 12%" and Gate A returns `FACT_PARITY_MISMATCH` with
`missing_atoms=["21%"]` — before any model is asked anything. That is the whole design.

---

## Numbers are not tuned by vibes

`rerank_low 0.45`, `rerank_high 0.75`, `score_window 0.15`, `nli_entailment_min 0.85`,
`quote_partial_ratio 98.0`, `max_retries 2`, … — the full set lives in `src/constants.py`
and `spec.md §6/§7`.

Changing any of them requires **all four**: a new test row, both `config/*.yaml` files,
`spec.md`, and `.cursorrules`. All four or none.

---

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CLAUDE.md`](CLAUDE.md) before your first
PR. The short version: the funnel is test-first, invariants are hard constraints rather
than style preferences, and a change is not done until `pytest -m "not model"`,
`ruff check .`, `mypy --strict src` and `scripts/check_config_parity.py` all pass.

- Design questions → open an issue quoting the `spec.md` section you disagree with.
- Security reports → [`SECURITY.md`](SECURITY.md), never a public issue.
- Behaviour expectations → [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

---

## License

Apache-2.0. See [`LICENSE`](LICENSE).
