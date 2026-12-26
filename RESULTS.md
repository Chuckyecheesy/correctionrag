# Results and proof of value

Measured outputs from this repository. Environment: `lite` preset on CPU,
Python 3.12.10, macOS arm64 (Darwin). Each command below can be rerun.

## Checks and measurements

| Check | Command | Measured result |
|---|---|---|
| Non-model test suite | `pytest -m "not model"` | 385 passed, 0 failed |
| Coverage gate | `pytest -m "not model" -k "not stays_under_five_milliseconds" --cov=verification --cov=graph --cov-fail-under=90` | 96.80% total; `graph/routing.py` 100%; `verification/nli_gate.py` 100% |
| Gate A latency, 4 claims, 200 repeats | `pei-rag eval --dataset latency --limit 200 --json` | p50 5.06 ms, p95 6.70 ms, p99 9.18 ms |
| FaithBench, 750 records, seed 42 | `pei-rag eval --dataset faithbench --data data/benchmarks/faithbench.jsonl --limit 750 --seed 42 --json` | κ 0.2372, agreement 0.7064 |
| Non-editable package install | `pip install --no-deps .` then `pei-rag eval --dataset latency --limit 5` | CLI runs; enforced by the CI job `package install (non-editable)` |

## Release targets: measured against target

| Metric | Target | Hard fail | Measured | Result |
|---|---|---|---|---|
| Gate A p99, 4 claims | ≤ 5 ms | > 20 ms | 9.18 ms | Target missed; hard fail not crossed (`hard_fail: false`) |
| FaithBench claim-level κ | ≥ 0.60 | < 0.40 | 0.2372 | Target missed; hard fail crossed (`hard_fail: true`, exit 1) |

The FaithBench result is an open gap, recorded by the evaluation gate rather than
hidden. The scoring path is deterministic and the full 750-record run emits the exact
numbers above.

## FaithBench breakdown (750 records, `lite`, seed 42)

| | Human faithful | Human unfaithful |
|---|---|---|
| **Predicted faithful** | TP 78 | FP 63 |
| **Predicted unfaithful** | FN 154 | TN 444 |

- Classified records: 739; unclassified: 11.
- Mapped clauses scored: 3,350; schema-invalid clauses: 160.
- Agreement: 0.7064; Cohen's κ: 0.2372.

## Engineering safeguards measured

- 385 unit and integration tests run with no models and no network.
- Coverage gate: at least 90% across `verification/` and `graph/`; current total is
  96.80%.
- CI jobs, all required by branch protection on `main`:
  `check (py3.11)`, `check (py3.12)`, `package install (non-editable)`.
- Static gates in CI: `ruff`, `mypy --strict src`, preset parity, docs/constants sync.
- Clean-install verification: fresh clone, fresh virtual environment, `make check`
  passes; non-editable install runs the CLI.

## Resume-ready bullets

- Built a fully local RAG engine that drops any sentence failing a three-gate
  verification funnel: pure-Python quote and number proof, local NLI entailment, and
  an adversarial LLM critic from a different model family.
- Wrote 385 unit and integration tests with 97% coverage on the verification and graph
  packages; CI enforces strict typing, preset parity, docs sync, and a non-editable
  package smoke test.
- Implemented repeatable RAGTruth and FaithBench evaluation harnesses with seeded
  sampling, explicit hard-fail targets, and a public Python API; documented a FaithBench
  κ score of 0.237 on 750 records as an open gap.
- Set up branch protection so three CI checks must pass before any merge to `main`.
