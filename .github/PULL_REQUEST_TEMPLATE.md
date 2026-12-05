## What this changes

<!-- One paragraph. Say why the change is needed, not what the diff contains. -->

## Spec reference

<!-- Which spec.md section does this implement, fix or change? "None" is a red flag. -->

## Gate impact

<!-- Which of Gate A / B / C, routing, assembly, draft parsing does this touch?
     If nothing, say so. If it relaxes an invariant, say what replaces the guarantee. -->

## Checks

- [ ] `pytest -m "not model"` passes
- [ ] `ruff check .` passes
- [ ] `mypy --strict src` passes
- [ ] `python scripts/check_config_parity.py` exits 0
- [ ] `python scripts/check_doc_sync.py` exits 0
- [ ] New behaviour has a test row, named after its `spec.md §19.1` ID where one exists
- [ ] A threshold change touched all four places: `src/constants.py`, both `config/*.yaml`,
      `spec.md`, `.cursorrules`/`CLAUDE.md`
- [ ] Any new failure mode has a `FailurePacket` code and a row in the §12.4 matrix
- [ ] No `# noqa` / `# type: ignore` added to silence an invariant
- [ ] Nothing in the request path reaches the network except Ollama on `127.0.0.1:11434`
- [ ] No corpus text, model artefact or benchmark output is committed

## Notes for the reviewer

<!-- Anything you are unsure about, alternatives you rejected, follow-up work you left out. -->
