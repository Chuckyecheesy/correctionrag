# Contributing to PEI-RAG

Thanks for looking. This project has an unusual amount of written design for its size, and
that is deliberate: the guarantees come from the contracts, so the contracts are where
changes start.

**Read before you write code, in this order:**

1. [`spec.md`](spec.md) — canonical. If anything else disagrees with it, that is a bug.
2. [`CLAUDE.md`](CLAUDE.md) — operating manual: repo map, commands, the 11 invariants.
3. [`.cursorrules`](.cursorrules) — the same laws, condensed.

Where to start: pick an open issue, or add a benchmark or test case for a failure you can
reproduce. `spec.md §19.1` lists the mandatory test matrix, and the README's
"30-second story" table points to the gates, the graph and the benchmark suite.

---

## Development setup

Python **3.11+** (3.12 is what CI runs). The repository uses a `src` layout where `src/`
itself is the package root, so imports read `from verification.deterministic import gate_a`.

```bash
git clone https://github.com/Chuckyecheesy/correctionrag.git
cd correctionrag
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Fast loop without torch (contracts, config, routing — most of the suite):

```bash
pip install pydantic PyYAML pytest
pytest -m "not model"
```

Checks that define "done" here:

```bash
python scripts/check_config_parity.py   # exits 0
pytest -m "not model"                   # green
pytest -m "not model" -k "not stays_under_five_milliseconds" \
  --cov=verification --cov=graph --cov-fail-under=90   # >= 90% on verification/ and graph/
ruff check .
mypy --strict src
```

`make check` runs all five, and CI uses the same commands. The coverage gate is on
`verification/` and `graph/` together; the release checklist requires at least 90% on
`verification/` and `graph/routing.py`.

---

## The two rules that shape every PR

**1. Test first.** Do not touch a graph edge, a threshold or a prompt before the failing
test exists. The mandatory matrix is `spec.md §19.1` (IDs `A*`, `B*`, `C*`, `R*`, `G*`, `P*`,
`D*`). If you are fixing a bug, the regression row that would have caught it is part of the
fix.

**2. Invariants are constraints, not preferences.** A PR that violates one is rejected, not
reviewed for style. The ones people trip over:

| Invariant | What it rules out |
|---|---|
| Gate A stays pure Python, `< 5 ms` | fuzzy quote matching via embeddings; calling a model to check a substring |
| Gate B is a classifier threshold, labels by substring | defaulting a missing `id2label` entry to PASS; NaN treated as pass |
| Gate C runs only after A and B | "the critic can check the quote too" |
| Drafter and critic are different families | one model doing both jobs to save VRAM |
| Locked claims are immutable | re-sending verified claims for regeneration |
| Assembly is deterministic | "polish the answer with the model" |
| Every loop is bounded and the bound is asserted exactly | `< 20` where the test should say `== 18` |
| Presets differ only in device/models/limits-of-speed | loosening `nli_entailment_min` for `full` |
| Fail closed | any path where uncertainty resolves to PASS |
| Per-claim draft parsing | all-or-nothing parsing that discards a whole draft over one bad field |

If an invariant is genuinely wrong, that is a `spec.md` discussion first — open an issue
quoting the section and the failure it causes. Do not quietly work around it in code.

---

## Changing a number

Thresholds and limits live in four places and must move together, all four or none:

1. `src/constants.py` (and `config/*.yaml` if it is preset-level),
2. **both** `config/lite.yaml` and `config/full.yaml` — parity is enforced in CI,
3. `spec.md` (§6/§7 plus any algorithm text that depends on it),
4. `.cursorrules` and the numbers block in `CLAUDE.md`.

Add the test row that pins the new behaviour. A number without a test is a rumour.

---

## Prompts

`src/prompts/*.md` are PEP 292 templates (`string.Template().substitute(...)`), never
`str.format` — the bodies contain literal JSON braces. Each prompt carries a load-bearing
law (closed world, atomicity, evidence verbatim-ness, number copying, modality preservation,
critic's default-FAIL). Removing one is a product change, so it needs a gate-level
justification: which failure does the gate now catch that it did not before?

Never add a hand-written JSON example to a prompt. It drifts from the schema and no test
can see it.

---

## Pull request checklist

- [ ] The change implements or fixes something named in `spec.md`.
- [ ] A failing test existed first; new cases include the regression row.
- [ ] `pytest -m "not model"`, `ruff check .`, `mypy --strict src` and
      `scripts/check_config_parity.py` all pass locally.
- [ ] No threshold changed without all four locations updated.
- [ ] Any new failure mode has a `FailurePacket` code, a row in the degradation matrix
      (`spec.md §12.4`), and a test.
- [ ] No `# noqa` / `# type: ignore` added to silence an invariant.
- [ ] Nothing in the request path reaches the network except Ollama on `127.0.0.1:11434`.
- [ ] No corpus content, model artefact or benchmark output containing source text is
      committed.
- [ ] Commits are focused, and the message says *why* rather than restating the diff.

Model-dependent tests are marked `@pytest.mark.model` and are run by a human on **both**
presets before a release. Exact-output diffing of local LLM text is not accepted: it is
flaky, and a flaky red teaches people to ignore red.

---

## Reporting bugs

Use the issue template. A useful report includes the preset, Python and OS versions, the
`RAGTrace` JSON for the failing question if you can produce one, and which gate disagreed
with you. "The answer was wrong" is not actionable if the funnel reports `VERIFIED` — that
would be a gate bug and needs the claim, the quote and the parent chunk to reproduce.

Security issues do **not** go in the issue tracker: see [`SECURITY.md`](SECURITY.md).

---

## License

Contributions are accepted under Apache-2.0, the license of the project.
