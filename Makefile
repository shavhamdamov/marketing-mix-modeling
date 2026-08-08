.PHONY: setup run test lint clean

VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

setup:
	python -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[bayesian,dev]"

run:
	$(PY) -m mmm.run --backend nnls

run-bayesian:
	$(PY) -m mmm.run --backend bayesian

test:
	$(PY) -m pytest -q

lint:
	$(VENV)/bin/ruff check src tests

clean:
	rm -rf outputs .pytest_cache .ruff_cache
