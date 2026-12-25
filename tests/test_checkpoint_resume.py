"""Checkpoint durability: a paused run survives a new graph instance.

This is the restart-resume proof from SPEC.md section 5: the first graph is
discarded entirely, and a second graph built against the same SQLite
checkpoint file resumes the run. In production terms the second instance is
a different process after a restart.
"""

from __future__ import annotations

from pathlib import Path

from langgraph.types import Command

from multiagent_platform.graph import build_graph, sqlite_checkpointer
from multiagent_platform.state import initial_state

QUESTION = "How do honey bees survive the winter?"
CONFIG = {"configurable": {"thread_id": "resume-test"}, "recursion_limit": 25}


def test_run_resumes_from_sqlite_checkpoint_in_a_new_graph_instance(tmp_path: Path) -> None:
    """Pause at approval, rebuild the graph on the same file, resume, complete."""
    db_path = tmp_path / "checkpoints.sqlite"

    with sqlite_checkpointer(db_path) as saver:
        first = build_graph(checkpointer=saver)
        paused = first.invoke(initial_state(QUESTION), CONFIG)
        assert paused.get("__interrupt__"), "run should pause at the approval gate"
    # The first graph and its checkpointer are gone at this point.

    with sqlite_checkpointer(db_path) as saver:
        second = build_graph(checkpointer=saver)
        result = second.invoke(Command(resume={"approved": True}), CONFIG)

    assert result["status"] == "approved"
    assert "[winter-cluster]" in result["final"]
