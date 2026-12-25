"""Tool allowlist enforcement and the MCP tool path."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from multiagent_platform.corpus import load_corpus
from multiagent_platform.graph import CORPUS_DIR, build_graph
from multiagent_platform.mcp_client import McpToolGateway
from multiagent_platform.state import initial_state
from multiagent_platform.tools import LocalToolGateway, ToolAccessDenied

QUESTION = "How do honey bees survive the winter?"


def test_gateway_allows_the_researcher_to_search() -> None:
    """The researcher's allowlisted search returns real evidence."""
    gateway = LocalToolGateway(load_corpus(CORPUS_DIR))
    evidence = gateway.search_corpus("researcher", ["honey", "bees"])
    assert evidence
    assert "winter-cluster" in {item.note_id for item in evidence}


def test_gateway_refuses_tools_outside_an_agents_allowlist() -> None:
    """Denied calls raise before any tool runs, for every gateway."""
    local = LocalToolGateway(load_corpus(CORPUS_DIR))
    with pytest.raises(ToolAccessDenied):
        local.search_corpus("analyst", ["honey"])
    with pytest.raises(ToolAccessDenied):
        local.search_corpus("critic", ["honey"])
    with pytest.raises(ToolAccessDenied):
        local.read_note("analyst", "winter-cluster")
    with pytest.raises(ToolAccessDenied):
        McpToolGateway().search_corpus("supervisor", ["honey"])
    # The critic's one allowed tool does work.
    assert local.read_note("critic", "winter-cluster") is not None


def test_mcp_gateway_calls_the_real_server_over_stdio() -> None:
    """The MCP gateway gets evidence from the spawned MCP server process."""
    gateway = McpToolGateway()
    evidence = gateway.search_corpus("researcher", ["honey", "bees", "survive"])
    assert "winter-cluster" in {item.note_id for item in evidence}
    note = gateway.read_note("researcher", "winter-cluster")
    assert note is not None and note.note_id == "winter-cluster"


def test_workflow_retrieves_evidence_through_mcp_by_default() -> None:
    """A default graph run pauses at the gate with MCP-retrieved evidence."""
    app = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "mcp"}, "recursion_limit": 25}
    result = app.invoke(initial_state(QUESTION), config)
    assert result.get("__interrupt__")
    evidence_ids = {item["note_id"] for item in result["evidence"]}
    assert "winter-cluster" in evidence_ids
    result = app.invoke(Command(resume={"approved": True}), config)
    assert result["status"] == "approved"
    assert "[winter-cluster]" in result["final"]
