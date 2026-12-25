"""Postgres checkpointer: pause in one graph instance, resume in another.

Skipped unless ``MAP_TEST_POSTGRES_DSN`` is set — the SQLite path is the
verified default, and this test exists to prove the Postgres path against
a real database (``docker compose up -d``, then run pytest with the DSN
pointing at it) rather than to mock one.
"""

from __future__ import annotations

import os

import pytest
from langgraph.types import Command

from multiagent_platform.graph import build_graph, postgres_checkpointer
from multiagent_platform.state import initial_state

DSN = os.environ.get("MAP_TEST_POSTGRES_DSN")

pytestmark = pytest.mark.skipif(
    not DSN, reason="MAP_TEST_POSTGRES_DSN not set; Postgres path not under test"
)

QUESTION = "How do honey bees survive the winter?"
CONFIG = {"configurable": {"thread_id": "postgres-resume"}, "recursion_limit": 25}


def test_run_resumes_from_a_postgres_checkpoint_in_a_new_graph_instance() -> None:
    """A run paused at the gate completes after the graph is rebuilt."""
    assert DSN
    with postgres_checkpointer(DSN) as saver:
        app = build_graph(checkpointer=saver)
        result = app.invoke(initial_state(QUESTION), CONFIG)
        assert result.get("__interrupt__")
    with postgres_checkpointer(DSN) as saver:
        app = build_graph(checkpointer=saver)
        result = app.invoke(Command(resume={"approved": True}), CONFIG)
        assert result["status"] == "approved"
        assert "[winter-cluster]" in result["final"]
