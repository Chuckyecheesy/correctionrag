# Changelog

All notable changes to this project are documented here.
The format follows Keep a Changelog, and versions use Semantic Versioning.

## [0.1.0] - 2026-12-26

First tagged alpha release of PEI-RAG.

### Added

- Local RAG pipeline with atomic Point-Evidence-Interpretation claims and three
  verification gates: pure-Python Gate A, local NLI Gate B, and separate-family
  critic Gate C.
- Ingestion for PDF, DOCX, HTML, Markdown, and TXT files, plus explicit
  ingest-time URL snapshots.
- Local retrieval, bounded graph execution, deterministic assembly, and CLI
  commands `ingest`, `refresh`, `ask`, and `eval`.
- Repeatable evaluation for RAGTruth, FaithBench, and Gate A latency, plus
  dataset converters and a documented public benchmark API.
- Unit and integration tests, preset parity checks, docs/constants sync check,
  non-editable install smoke job, and contributor documentation.

### Measured results — `lite` CPU preset

Environment: Python 3.12.10, macOS arm64.

- Non-model test suite: 415 passed; coverage 96.80% (`verification/` and `graph/`).
- Gate A latency (4 claims, 200 repeats): p99 9.18 ms. Target ≤ 5 ms missed;
  hard fail > 20 ms not crossed.
- FaithBench (750 records, seed 42): κ 0.2454, agreement 0.7147; TP 74, TN 462,
  FP 49, FN 165. Target ≥ 0.60 missed; hard fail < 0.40 crossed
  (`hard_fail: true`, exit 1). Mapped clauses: 3,670; schema-invalid: 117.
- Non-editable package install: smoke check passed in CI.

### Notes and limits

- This is an alpha release on the `lite` CPU preset. The `full` GPU preset and
  model-dependent tests (`pytest -m model`) were not run for this release.
- The `lite` preset takes minutes per answer.
- FaithBench κ is an open gap below target. See [`RESULTS.md`](RESULTS.md) for
  commands and the full breakdown.
- No RAGTruth score is reported in this release note.
