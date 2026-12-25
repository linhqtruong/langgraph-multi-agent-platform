VENV := .venv
PY := $(VENV)/bin/python

.PHONY: setup test lint demo

setup:
	python3.12 -m venv $(VENV)
	$(VENV)/bin/pip install -e ".[dev]"

test:
	$(PY) -m pytest

lint:
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

demo:
	$(PY) -m multiagent_platform.cli "How do honey bees survive the winter?"
