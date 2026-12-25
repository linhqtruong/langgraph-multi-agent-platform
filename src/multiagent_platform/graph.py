"""Graph assembly and checkpointer helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from multiagent_platform.corpus import CorpusNote
from multiagent_platform.mcp_client import McpToolGateway
from multiagent_platform.models import FakeModelAdapter, ModelAdapter
from multiagent_platform.nodes import (
    approval_node,
    make_analyst,
    make_critic,
    make_researcher,
    make_supervisor,
    route_after_supervisor,
)
from multiagent_platform.reliability import Budgets, RetryPolicy
from multiagent_platform.state import WorkflowState
from multiagent_platform.tools import LocalToolGateway, ToolGateway

CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "corpus"
"""Location of the in-repo sample corpus, relative to the package."""


def build_graph(
    checkpointer: object | None = None,
    adapter: ModelAdapter | None = None,
    notes: list[CorpusNote] | None = None,
    gateway: ToolGateway | None = None,
    budgets: Budgets | None = None,
    retry_policy: RetryPolicy | None = None,
) -> CompiledStateGraph:
    """Assemble and compile the workflow graph.

    Defaults give the fully offline demo: the deterministic fake adapter and
    the in-repo sample corpus, with the researcher calling its tools through
    the MCP server. Pass a real adapter to run against a real model, a
    custom ``notes`` list to research over a different in-memory corpus (the
    researcher then uses the local gateway, since the MCP server serves the
    in-repo corpus), or an explicit ``gateway`` to override both.
    ``budgets`` and ``retry_policy`` configure the Stage 4 reliability pack
    (see :mod:`multiagent_platform.reliability`); both default to the
    documented standard values.
    """
    adapter = adapter or FakeModelAdapter()
    if gateway is None:
        if notes is not None:
            gateway = LocalToolGateway(notes)
        else:
            gateway = McpToolGateway()
    limits = budgets or Budgets()

    builder = StateGraph(WorkflowState)
    builder.add_node("supervisor", make_supervisor(adapter, limits))
    builder.add_node("researcher", make_researcher(adapter, gateway, retry_policy))
    builder.add_node("analyst", make_analyst(adapter))
    builder.add_node("critic", make_critic(limits.max_revisions))
    builder.add_node("approval", approval_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "critic": "critic",
            "approval": "approval",
            "end": END,
        },
    )
    for worker in ("researcher", "analyst", "critic", "approval"):
        builder.add_edge(worker, "supervisor")

    return builder.compile(checkpointer=checkpointer)


@contextmanager
def sqlite_checkpointer(db_path: Path) -> Iterator[SqliteSaver]:
    """Yield a ``SqliteSaver`` on ``db_path``, creating parent directories."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(db_path)) as saver:
        yield saver


@contextmanager
def postgres_checkpointer(dsn: str) -> Iterator[object]:
    """Yield a Postgres checkpointer for ``dsn``, creating its tables.

    The Postgres saver lives in the optional ``postgres`` extra
    (``langgraph-checkpoint-postgres``); the import is lazy so the default
    SQLite path never pays for it. Bring the database up with
    ``docker compose up -d`` (see docker-compose.yml).
    """
    from langgraph.checkpoint.postgres import PostgresSaver

    with PostgresSaver.from_conn_string(dsn) as saver:
        saver.setup()
        yield saver
