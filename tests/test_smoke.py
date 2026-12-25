"""End-to-end behavior of the workflow with the deterministic fake adapter."""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from multiagent_platform.graph import build_graph
from multiagent_platform.state import initial_state

QUESTION = "How do honey bees survive the winter?"
CONFIG = {"configurable": {"thread_id": "smoke"}, "recursion_limit": 25}


def run_to_approval() -> tuple[object, dict]:
    """Run a fresh graph until it pauses at the approval gate."""
    app = build_graph(checkpointer=InMemorySaver())
    result = app.invoke(initial_state(QUESTION), CONFIG)
    return app, result


def test_workflow_pauses_at_the_approval_gate() -> None:
    """The run must not finalize anything before a human decides."""
    _, result = run_to_approval()
    assert result.get("__interrupt__"), "expected the run to pause at the approval gate"
    assert result["final"] == ""
    payload = result["__interrupt__"][0].value
    assert payload["draft"], "the reviewer must see the draft"
    assert payload["citations"], "the reviewer must see the citations"


def test_approved_run_produces_a_cited_synthesis() -> None:
    """After approval, the final synthesis carries resolvable citations."""
    app, _ = run_to_approval()
    result = app.invoke(Command(resume={"approved": True}), CONFIG)
    assert result["status"] == "approved"
    assert "[winter-cluster]" in result["final"]
    assert "[honey-stores]" in result["final"]
    visited = [entry.split(":")[0] for entry in result["trace"]]
    assert visited.index("researcher") < visited.index("analyst") < visited.index("critic")


def test_rejected_run_publishes_nothing() -> None:
    """A rejection ends the run with no final output."""
    app, _ = run_to_approval()
    result = app.invoke(Command(resume={"approved": False}), CONFIG)
    assert result["status"] == "rejected"
    assert result["final"] == ""
