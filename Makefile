# PEI-RAG — developer entry points. `make check` is what CI runs.
PYTHON ?= python
PEI    ?= $(PYTHON) -m cli
PRESET ?= lite
DATASET ?= ragtruth
LIMIT  ?= 150

.DEFAULT_GOAL := help

.PHONY: help install dev test test-model coverage lint fmt typecheck parity docsync check demo ingest ask eval clean

help:  ## Show this list
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Runtime dependencies only
	$(PYTHON) -m pip install -e .

dev:  ## Runtime + test/lint/type dependencies
	$(PYTHON) -m pip install -e ".[dev]"

test:  ## CI suite: no models, no network
	$(PYTHON) -m pytest -m "not model"

coverage:  ## Coverage gate: >= 90% on verification/ and graph/; Gate A timing test excluded
	$(PYTHON) -m pytest -m "not model" -k "not stays_under_five_milliseconds" --cov=verification --cov=graph --cov-report=term-missing --cov-fail-under=90

test-model:  ## Human-run, both presets, before a release
	$(PYTHON) -m pytest -m model

lint:  ## Ruff
	$(PYTHON) -m ruff check .

fmt:  ## Ruff formatter
	$(PYTHON) -m ruff format .

typecheck:  ## mypy strict over src/
	$(PYTHON) -m mypy --strict src

parity:  ## lite/full config parity gate (must exit 0)
	$(PYTHON) scripts/check_config_parity.py

docsync:  ## spec/CLAUDE/.cursorrules vs src/constants.py (must exit 0)
	$(PYTHON) scripts/check_doc_sync.py

check: parity docsync lint typecheck test coverage  ## Everything CI runs

demo:  ## Offline walkthrough: VERIFIED, PARTIAL_VERIFIED and refused paths
	$(PYTHON) scripts/demo_walkthrough.py

ingest:  ## make ingest DIR=./data/raw PRESET=lite
	$(PYTHON) -m cli ingest $(DIR) --preset $(PRESET)

ask:  ## make ask Q="..." PRESET=lite
	$(PYTHON) -m cli ask "$(Q)" --preset $(PRESET)

eval:  ## make eval DATASET=ragtruth LIMIT=150 [DATA=path]
	$(PYTHON) -m cli eval --dataset $(DATASET) --limit $(LIMIT) $(if $(DATA),--data $(DATA))

clean:  ## Remove caches and build output
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info htmlcov .coverage
