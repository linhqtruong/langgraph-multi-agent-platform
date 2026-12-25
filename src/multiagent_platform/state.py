"""Typed state and boundary models for the workflow.

The graph state is a LangGraph ``TypedDict`` whose values are all JSON-native,
so checkpoints serialize cleanly to SQLite (Stage 1) or Postgres (Stage 2).
Structured payloads cross node boundaries as Pydantic models and are validated
before they enter state; what is stored is the model's JSON dump.

Stage 4 adds the reliability fields: a step counter and start time for the
budget checks, a draft hash for loop detection, a terminal reason that says
*why* a run stopped, and a structured ``events`` log (budget, retry, and
error events) persisted alongside the human-readable ``trace`` so later
stages can analyze runs without re-parsing strings.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, Field

MAX_REVISIONS = 2
"""Maximum analyst revisions after a failed critique before the run fails."""


class Evidence(BaseModel):
    """One retrieved corpus note, validated before it enters state."""

    note_id: str
    title: str
    claim: str
    excerpt: str
    score: float = Field(ge=0.0)


class Critique(BaseModel):
    """The critic's mechanical verdict on a draft."""

    passed: bool
    issues: list[str] = Field(default_factory=list)
    checked_claims: int = Field(ge=0)


def merge_evidence(
    existing: list[dict[str, Any]], new: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Merge evidence lists, deduplicating by ``note_id``, order-preserving."""
    merged = list(existing)
    seen = {item["note_id"] for item in merged}
    for item in new:
        if item["note_id"] not in seen:
            merged.append(item)
            seen.add(item["note_id"])
    return merged


class WorkflowState(TypedDict, total=False):
    """State carried through the research workflow graph."""

    question: str
    plan: list[str]
    evidence: Annotated[list[dict[str, Any]], merge_evidence]
    draft: str
    citations: list[str]
    critique: dict[str, Any] | None
    revision_count: int
    status: str
    final: str
    trace: Annotated[list[str], operator.add]
    tokens_used: Annotated[int, operator.add]
    # Stage 4 reliability fields.
    steps_used: Annotated[int, operator.add]
    started_at: float
    draft_hash: str
    unchanged_drafts: int
    terminal_reason: str
    events: Annotated[list[dict[str, Any]], operator.add]


def initial_state(question: str) -> WorkflowState:
    """Return a fresh state for a new run on ``question``."""
    return WorkflowState(
        question=question,
        plan=[],
        evidence=[],
        draft="",
        citations=[],
        critique=None,
        revision_count=0,
        status="running",
        final="",
        trace=[],
        tokens_used=0,
        steps_used=0,
        started_at=0.0,
        draft_hash="",
        unchanged_drafts=0,
        terminal_reason="",
        events=[],
    )
