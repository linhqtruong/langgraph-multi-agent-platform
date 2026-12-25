# Contributing

This repository is a public portfolio artifact, so the quality bar is part of
the product. Contributions (including the owner's) follow these rules:

## Standards

- **Typing:** Python is fully type-annotated. No untyped public functions.
- **Structured data:** anything crossing a node boundary is a Pydantic model
  or a JSON-native value validated through one. See `SPEC.md` section 3.
- **Lint and format:** Ruff, configured in `pyproject.toml`. Committed code
  passes `make lint` (ruff check + ruff format --check) clean.
- **Tests:** every behavior change ships with a test named for the behavior it
  proves. `make test` must be green before a change is called done.
- **No TODOs in committed code.** Future work is tracked in `SPEC.md`, not in
  comments.
- **Docs:** public modules, classes, and functions carry docstrings. README
  claims must be true of the code as committed; roadmap items are labeled as
  roadmap.

## Workflow

```bash
make setup   # create .venv and install the project with dev tools
make test    # run the test suite
make lint    # ruff check + format check
make demo    # run the offline workflow demo end to end
```
