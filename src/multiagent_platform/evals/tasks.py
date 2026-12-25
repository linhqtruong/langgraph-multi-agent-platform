"""The golden eval task set: schema and loader.

Tasks live in ``evals/tasks.jsonl`` (one JSON object per line) so the set
is diffable and reviewable. Each task names the evidence a correct answer
should rest on — or declares itself ``unanswerable``, in which case the
correct behavior is abstention and the scoring rubric in
:mod:`~multiagent_platform.evals.scoring` applies. The design of the set
(categories, mix, distractor construction) is documented in
``evals/README.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

CATEGORIES = frozenset({"straightforward", "multi_note", "distractor_resistance", "unanswerable"})
"""The four task categories in the golden set."""


class EvalTask(BaseModel):
    """One golden task."""

    id: str
    category: str
    question: str
    expected_evidence: list[str] = Field(default_factory=list)
    """Note ids a correct answer should retrieve and cite (empty if unanswerable)."""

    distractor_ids: list[str] = Field(default_factory=list)
    """Tempting notes that must NOT be cited for this task."""

    unanswerable: bool = False
    """True when the corpus does not cover the question; success is abstention."""

    scoring_notes: str = ""
    """Human-readable note on what a correct answer contains."""


def load_tasks(path: Path) -> list[EvalTask]:
    """Load and validate the task set at ``path``.

    Raises ``ValueError`` on duplicate ids or an unknown category, so a
    malformed set fails loudly before any model call is made.
    """
    tasks: list[EvalTask] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        task = EvalTask.model_validate(json.loads(line))
        if task.id in seen:
            raise ValueError(f"Duplicate task id in {path}: {task.id}")
        if task.category not in CATEGORIES:
            raise ValueError(f"Task {task.id}: unknown category {task.category!r}")
        if task.unanswerable and task.expected_evidence:
            raise ValueError(f"Task {task.id}: unanswerable tasks expect no evidence")
        seen.add(task.id)
        tasks.append(task)
    return tasks
