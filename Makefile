VENV := .venv
PY := $(VENV)/bin/python

.PHONY: setup test lint demo api web-install web-build web-dev

setup:
	python3.12 -m venv $(VENV)
	$(VENV)/bin/pip install -e ".[dev,api]"

test:
	$(PY) -m pytest

lint:
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

demo:
	$(PY) -m multiagent_platform.cli "How do honey bees survive the winter?"

api:
	$(VENV)/bin/uvicorn multiagent_platform.api:app --host 127.0.0.1 --port 8000

web-install:
	cd web && npm install

web-build:
	cd web && npm run build

web-dev:
	cd web && npm run dev
