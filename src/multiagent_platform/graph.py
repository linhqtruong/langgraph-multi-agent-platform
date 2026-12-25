"""Graph assembly and checkpointer helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from multiagent_platform.corpus import CorpusNote, load_corpus
from multiagent_platform.models import FakeModelAdapter, ModelAdapter
from multiagent_platform.nodes import (
    approval_node,
    make_analyst,
    make_critic,
    make_researcher,
    make_supervisor,
    route_after_supervisor,
)
from multiagent_platform.state import WorkflowState

CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "corpus"
"""Location of the in-repo sample corpus, relative to the package."""


def build_graph(
    checkpointer: object | None = None,
    adapter: ModelAdapter | None = None,
    notes: list[CorpusNote] | None = None,
) -> CompiledStateGraph:
    """Assemble and compile the workflow graph.

    Defaults give the fully offline demo: the deterministic fake adapter and
    the in-repo sample corpus. Pass a real adapter or a different corpus to
    run the same graph against real models and data.
    """
    adapter = adapter or FakeModelAdapter()
    notes = notes if notes is not None else load_corpus(CORPUS_DIR)

    builder = StateGraph(WorkflowState)
    builder.add_node("supervisor", make_supervisor(adapter))
    builder.add_node("researcher", make_researcher(adapter, notes))
    builder.add_node("analyst", make_analyst(adapter))
    builder.add_node("critic", make_critic())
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
