# Only targets that have actually been run and observed appear here.
# `data` and `results` are also directory names, so they must be declared phony or make
# considers them already satisfied and silently does nothing.
.PHONY: help setup data verify run sensitivities all test lint fmt lock clean

PY   := ./.venv/bin/python
JOBS ?= 8

help:            ## show this help
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup:           ## create the venv and install the package with dev extras
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

data:            ## download SPY into the content-addressed cache (THE ONLY NETWORK TARGET)
	$(PY) -m regimes.cli data

verify:          ## check the cached panel still matches its committed manifest
	$(PY) -m regimes.cli verify

run:             ## the primary specification, from the cache
	$(PY) -m regimes.cli run --jobs $(JOBS)

sensitivities:   ## primary plus every pre-registered sensitivity (slow: ~15 min)
	$(PY) -m regimes.cli sensitivities --jobs $(JOBS)

all:             ## verify, then reproduce every number and figure in the README
	$(MAKE) verify
	$(PY) -m regimes.cli all --jobs $(JOBS)

test:            ## run the test suite
	$(PY) -m pytest

lint:            ## static checks
	$(PY) -m ruff check src tests

fmt:             ## apply formatting
	$(PY) -m ruff format src tests
	$(PY) -m ruff check --fix src tests

lock:            ## regenerate requirements.lock from the current environment
	$(PY) -m pip freeze --exclude-editable > requirements.lock

clean:           ## remove generated results and caches (NOT the data cache)
	rm -rf results .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
