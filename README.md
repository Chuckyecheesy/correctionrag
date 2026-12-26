# PEI-RAG

**Verified retrieval for open-weight models, running entirely on your machine.**

Every sentence that reaches the user has been checked against the source text three
times: a verbatim quote proof, an entailment classifier, and an adversarial critique. A
claim that fails any layer is dropped, not softened. When nothing survives, the engine
says so.

No hosted APIs. No telemetry. Corpus, index and models stay on disk.

---

## The 30-second story

- **The problem:** open-weight models invent facts, and a prompt that says "do not
  hallucinate" cannot prove a sentence came from the document.
- **The fix:** every answer is built from atomic claims that pass three gates. Gate A
  proves the quote is verbatim and the numbers match (pure Python). Gate B checks that
  the quote entails the point (local NLI model). Gate C checks the interpretation against
  the full chunk (critic from a different model family). A claim that fails is dropped.
- **What runs today:** the full pipeline on the `lite` CPU preset (`pei-rag ingest`,
  `ask`, `eval`), plus repeatable RAGTruth, FaithBench and Gate A latency metrics. The
  contracts and non-model suite need no models or network: `make check`.

| I want to... | Start here |
|---|---|
| See the three paths in action | [One-command demo](#one-command-demo) |
| Use the engine | [Quickstart for users](#quickstart-for-users) |
| Understand the guarantees | [`spec.md`](spec.md), then [`CLAUDE.md`](CLAUDE.md) |
| Review the code | `src/verification/` (gates), `src/graph/` (funnel and assembly), `src/benchmarks/` (metrics) |
| Contribute | [`CONTRIBUTING.md`](CONTRIBUTING.md), then `make check` |

---

## Results at a glance

Measured on the `lite` CPU preset (Python 3.12.10, macOS arm64). Commands, outputs,
and resume-ready bullets are in [`RESULTS.md`](RESULTS.md).

| Check | Measured result |
|---|---|
| Non-model test suite | 438 passed |
| Coverage gate (`verification/` + `graph/`) | 97.03% |
| Gate A p99, 4 claims | 9.18 ms (target ≤ 5 ms: missed; hard fail > 20 ms: not crossed) |
| FaithBench, 750 records, `lite`, seed 42 | κ 0.2454, agreement 0.7147 (target ≥ 0.60: missed; hard fail < 0.40) |
| Non-editable install | works; enforced by the CI job `package install (non-editable)` |

---

## One-command demo

Run the verified, partial and refused paths on a small synthetic corpus in
`examples/demo_corpus/`:

```bash
make demo
# or directly: python scripts/demo_walkthrough.py
```

The walkthrough runs the real graph, Gate A, routing and assembly, and prints each node
trace plus the Gate A/B/C verdicts for every claim. Model replies are scripted so the
demo is deterministic and needs no models or network. It shows:

- **`VERIFIED`**: one claim passes Quote, entailment and critique.
- **`PARTIAL_VERIFIED`**: one claim passes all gates; a second fails Gate B through the
  retry budget. The answer keeps the verified claim and says coverage is partial.
- **`INSUFFICIENT_RETRIEVAL`**: a `HARD_LOW` retrieval exits before any model call and
  returns the fallback string with no gate trace.

The corpus files are ordinary Markdown, so you can also ingest them with
`pei-rag ingest examples/demo_corpus --preset lite` and ask the same questions with real
models.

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

**Alpha, v0.1.0, but usable end to end.** The design is complete and frozen in [`spec.md`](spec.md),
and the full pipeline runs locally on the `lite` CPU preset. See [`CHANGELOG.md`](CHANGELOG.md)
for the v0.1.0 release notes and measured results.

| Area | State |
|---|---|
| Specification, operating manual, invariant checklist | ✅ complete (`spec.md`, `CLAUDE.md`, `.cursorrules`) |
| Data contracts (pydantic v2), constants, config loading | ✅ complete (`src/models.py`, `src/constants.py`, `src/config.py`) |
| Ingestion, retrieval, gates A/B/C, graph, LLM layer | ✅ complete (`src/ingestion/`, `src/retrieval/`, `src/verification/`, `src/graph/`, `src/llm/`) |
| CLI: `ingest`, `refresh`, `ask`, `eval` | ✅ complete (`src/cli.py`) |
| Model download script | ✅ complete (`scripts/download_models.py`) |
| Preset parity gate + unit/integration suite | ✅ complete (`scripts/check_config_parity.py`, `pytest -m "not model"`) |
| Repeatable metrics: `pei-rag eval` (RAGTruth, end-to-end audits, answerability, FaithBench, Gate A latency) | ✅ complete (`src/benchmarks/`) |

Model-dependent release checks (`pytest -m model`) and the `full` GPU preset are run by a
maintainer on the target hardware, not in CI. Contributions that add benchmark coverage
and test cases are welcome.

---

## Repeatable metrics

`pei-rag eval` prints measured metrics, a pass/fail line for each release target, and
exits 1 when a hard-fail limit is crossed. The same dataset, `--limit` and `--seed` give
the same sample every time.

```bash
pei-rag eval --dataset latency --limit 200        # Gate A p99 for 4 claims, no models
pei-rag eval --dataset ragtruth --data data/benchmarks/ragtruth.jsonl --limit 150 --json
pei-rag eval --dataset ragtruth_e2e --data data/benchmarks/ragtruth_e2e.jsonl
pei-rag eval --dataset answerability --preset lite
pei-rag eval --dataset faithbench --data data/benchmarks/faithbench.jsonl --limit 150
```

Datasets are local JSONL files with one record per line. The RAGTruth and FaithBench
files live under `data/benchmarks/` (git-ignored) and never contain source text in the
repository. The synthetic answerability fixture is committed at
`examples/answerability/questions.jsonl`; it has answerable questions with expected
facts and unanswerable questions that should be refused. Its questions use facts in
`examples/demo_corpus/`. Ingest that corpus before running the real answerability eval:

```bash
pei-rag ingest examples/demo_corpus --preset lite
pei-rag eval --dataset answerability --preset lite
```

Convert official files with:

```bash
python scripts/convert_benchmarks.py ragtruth --responses response.jsonl --source-info source_info.jsonl --output data/benchmarks/ragtruth.jsonl
python scripts/convert_benchmarks.py faithbench --input data_for_release/batch_*.json --output data/benchmarks/faithbench.jsonl
```

- RAGTruth record: `{"id": "...", "context": "...", "question": "...", "spans":
  [{"text": "...", "label": "hallucinated|faithful", "implicit_true": false}]}`.
- RAGTruth end-to-end record: `{"id": "...", "context": "...", "question": "...",
  "claims": [{"text": "...", "supported": true}]}`. `claims` holds the emitted locked
  claims after an engine run; a human sets `supported`. `claims: []` is a refusal.
- Answerability record: `{"id": "...", "question": "...", "expected_facts": ["..."]}`.
  Each question is answerable from the indexed corpus. A fact match ignores case and
  punctuation, so `$35` matches `costs $35.`.
- FaithBench record: `{"id": "...", "context": "...", "summary": "...", "label":
  "faithful|unfaithful"}`.

RAGTruth reports hallucination recall, true-claim acceptance and span F1; `implicit_true`
spans are reported separately. RAGTruth end-to-end reports `ucr` (unsupported claims /
emitted claims) and `coverage` (questions with at least one emitted claim / questions).
Answerability reports `coverage`, `over_refusal` (answerable questions with no locked
claim / questions), `expected_fact_recall`, and `useful_answer_rate` (questions where all
expected facts appear in emitted claims). FaithBench reports Cohen's kappa. Spans or
sentences that cannot form a valid claim are counted as `schema_invalid` and excluded
from the rates. Only aggregate metrics are printed, never dataset text.

Python callers import the same operations from the `benchmarks` package, not from its
submodules:

```python
from pathlib import Path

from benchmarks import convert_faithbench, format_report, run_eval, write_jsonl

report = run_eval("faithbench", data=Path("data/benchmarks/faithbench.jsonl"))
print(format_report(report))
```

---

## Quickstart for users

You need Python 3.11 or 3.12, [Ollama](https://ollama.com) running on your machine, and
about 8 GB of RAM for the `lite` preset. The first run downloads several GB of models; all
of them stay on disk and no request leaves your machine.

```bash
# 1. Clone the repo and install it in a virtual environment
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .

# 2. Download the lite models (Ollama pulls + Hugging Face cache + fastembed BM25)
python scripts/download_models.py --preset lite

# 3. Put your documents in ./data/raw (PDF, DOCX, HTML, MD or TXT)
#    and build the index
pei-rag ingest ./data/raw --preset lite

# 4. Ask a question
pei-rag ask "What was revenue growth in 2021?" --preset lite
pei-rag ask "What was revenue growth in 2021?" --preset lite --json
```

Notes:

- `--json` prints the full trace: the claims, each gate result, failure packets and timing.
- To rebuild the index from scratch, run `pei-rag ingest ./data/raw --preset lite --wipe --yes`.
- To ingest a web page, add `--url https://example.com/policy` to `pei-rag ingest`. The
  page is saved locally under `data/raw/urls/` with its source URL. The quote is verified
  against that saved snapshot, and the answer's Sources section shows the URL as a
  clickable link with a text fragment that highlights the quoted text in supporting
  browsers when the live page still contains it. Re-ingesting the same URL with `--url`
  replaces that page's old chunks automatically, even when its redirect target changed;
  no `--wipe` is needed. Later `pei-rag ask` runs never touch the network.
- When no claim survives all three gates, the answer is the exact fallback string
  `Insufficient verified evidence in the sources`. That is a normal, verified outcome.
- The `lite` preset runs on CPU and takes tens of seconds to minutes per answer.
- If you do not install the package (`pip install -e .`), run the same commands as
  `PYTHONPATH=src python -m cli ...` from the repo root.

`data/raw/` and `data/qdrant/` are git-ignored. Corpus content, model artefacts and
benchmark outputs containing source text never enter the repository.

---

## Quickstart for developers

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
make check        # parity + doc sync + lint + strict types + tests + coverage gate
```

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

## Feedback and security

- Bugs, feature requests, and general feedback: use the
  [GitHub issue chooser](https://github.com/Chuckyecheesy/correctionrag/issues/new/choose).
- Security vulnerabilities: do not open a public issue. Use the
  [private security advisory form](https://github.com/Chuckyecheesy/correctionrag/security/advisories/new).
  See [`SECURITY.md`](SECURITY.md) for scope and what to include.

---

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CLAUDE.md`](CLAUDE.md) before your first
PR. The short version: the funnel is test-first, invariants are hard constraints rather
than style preferences, and a change is not done until `pytest -m "not model"`,
`ruff check .`, `mypy --strict src` and `scripts/check_config_parity.py` all pass.

- Design questions → [open an issue](https://github.com/Chuckyecheesy/correctionrag/issues/new/choose)
  quoting the `spec.md` section you disagree with.
- Security reports → [private security advisory](https://github.com/Chuckyecheesy/correctionrag/security/advisories/new),
  never a public issue. See [`SECURITY.md`](SECURITY.md).
- Behaviour expectations → [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

---

## License

Apache-2.0. See [`LICENSE`](LICENSE).
