"""Stage 5 eval harness: golden tasks, scorers, failure labels, gate.

The harness runs the multi-agent workflow and the single-agent baseline
over the same golden task set (``evals/tasks.jsonl``), scores both with
deterministic scorers (no LLM judge), labels every failure with the MAST
taxonomy via a rule-based classifier, and persists the full trace of
every run under ``evals/results/`` as the reproducibility record.

Modules:

- :mod:`~multiagent_platform.evals.tasks` — the golden task set schema.
- :mod:`~multiagent_platform.evals.recording` — a tool gateway wrapper
  that records every tool call (including allowlist denials).
- :mod:`~multiagent_platform.evals.scoring` — the deterministic scorers.
- :mod:`~multiagent_platform.evals.labels` — the MAST failure classifier.
- :mod:`~multiagent_platform.evals.runner` — runs both systems and
  writes the result artifacts.
- :mod:`~multiagent_platform.evals.gate` — the CI regression gate.
"""
