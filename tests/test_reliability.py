"""Stage 4 failure-recovery suite: fault injection, no real network.

Every test drives the graph (or the retry unit) with a stub that fails in
one specific way and asserts the *terminal status* of the run and that
nothing was published — not merely that an exception flew by. Budget and
loop terminations, tool errors and timeouts, malformed model output, and
an unreachable model endpoint all land in explicit, inspectable states.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from multiagent_platform import cli
from multiagent_platform.corpus import CorpusNote, load_corpus
from multiagent_platform.graph import CORPUS_DIR, build_graph, sqlite_checkpointer
from multiagent_platform.models import FakeModelAdapter, ModelOutputError
from multiagent_platform.ollama import OllamaAdapter
from multiagent_platform.reliability import Budgets, RetryPolicy, call_with_retry
from multiagent_platform.state import Evidence, initial_state
from multiagent_platform.tools import (
    LocalToolGateway,
    ToolAccessDenied,
    ToolTimeoutError,
    TransientToolError,
)

QUESTION = "How do honey bees survive the winter?"
CONFIG = {"configurable": {"thread_id": "reliability"}, "recursion_limit": 25}
NO_BACKOFF = RetryPolicy(max_attempts=3, base_delay_seconds=0.0)


class StubGateway:
    """A gateway that raises ``error`` for the first ``failures`` searches."""

    def __init__(self, error: Exception, failures: int) -> None:
        self._inner = LocalToolGateway(load_corpus(CORPUS_DIR))
        self._error = error
        self._failures = failures
        self.calls = 0

    def search_corpus(self, agent: str, terms: list[str], limit: int = 4) -> list[Evidence]:
        """Fail as configured, then delegate to the real local gateway."""
        self.calls += 1
        if self.calls <= self._failures:
            raise self._error
        return self._inner.search_corpus(agent, terms, limit=limit)

    def read_note(self, agent: str, note_id: str) -> CorpusNote | None:
        """Delegate reads to the real local gateway."""
        return self._inner.read_note(agent, note_id)


class UncitedDraftAdapter(FakeModelAdapter):
    """A model whose drafts never carry a citation, however often revised."""

    def compose(self, question: str, evidence: list[Evidence]) -> str:
        """Return the same uncited sentence every time."""
        return "Bees simply wait for spring, probably."


class BrokenDraftAdapter(FakeModelAdapter):
    """A model whose output never validates (persistent ModelOutputError)."""

    def compose(self, question: str, evidence: list[Evidence]) -> str:
        """Raise the way the Ollama adapter does after its bounded retries."""
        raise ModelOutputError("stub: no schema-valid draft in 3 attempts")


def run_graph(**kwargs: Any) -> dict[str, Any]:
    """Invoke a fresh in-memory graph on the sample question."""
    app = build_graph(checkpointer=InMemorySaver(), **kwargs)
    return app.invoke(initial_state(QUESTION), CONFIG)


def test_transient_tool_failure_recovers_and_the_run_completes() -> None:
    """Two transient search failures are retried; the run still completes."""
    gateway = StubGateway(TransientToolError("server busy"), failures=2)
    app = build_graph(checkpointer=InMemorySaver(), gateway=gateway, retry_policy=NO_BACKOFF)
    result = app.invoke(initial_state(QUESTION), CONFIG)
    assert gateway.calls == 3
    assert result.get("__interrupt__"), "the recovered run should reach the approval gate"
    assert any("attempt 1 failed" in entry for entry in result["trace"])
    assert any(event["event"] == "tool_retry" for event in result["events"])
    result = app.invoke(Command(resume={"approved": True}), CONFIG)
    assert result["status"] == "approved"
    assert result["final"]


def test_tool_error_after_retries_ends_the_run_with_an_explicit_status() -> None:
    """A search tool that always fails transiently ends the run as error."""
    gateway = StubGateway(TransientToolError("server busy"), failures=99)
    result = run_graph(gateway=gateway, retry_policy=NO_BACKOFF)
    assert gateway.calls == 3
    assert result["status"] == "error"
    assert result["terminal_reason"].startswith("tool_error:")
    assert "TransientToolError" in result["terminal_reason"]
    assert result["final"] == ""
    assert any(event["event"] == "run_error" for event in result["events"])


def test_tool_timeout_is_bounded_and_reported_as_a_run_error() -> None:
    """A tool that always times out is retried per policy, then reported."""
    gateway = StubGateway(ToolTimeoutError("exceeded 30s"), failures=99)
    result = run_graph(gateway=gateway, retry_policy=NO_BACKOFF)
    assert gateway.calls == 3
    assert result["status"] == "error"
    assert "ToolTimeoutError" in result["terminal_reason"]
    assert result["final"] == ""


def test_allowlist_denial_is_deterministic_and_never_retried() -> None:
    """An allowlist denial propagates immediately: exactly one tool call."""
    gateway = StubGateway(ToolAccessDenied("denied by allowlist"), failures=99)
    app = build_graph(checkpointer=InMemorySaver(), gateway=gateway, retry_policy=NO_BACKOFF)
    with pytest.raises(ToolAccessDenied):
        app.invoke(initial_state(QUESTION), CONFIG)
    assert gateway.calls == 1


def test_retry_policy_retries_transient_errors_with_backoff() -> None:
    """The retry unit retries transient errors and records the delays."""
    attempts = {"count": 0}
    delays: list[float] = []

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TransientToolError("busy")
        return "ok"

    policy = RetryPolicy(max_attempts=3, base_delay_seconds=0.5)
    assert call_with_retry(flaky, policy, sleep=delays.append) == "ok"
    assert attempts["count"] == 3
    assert delays == [0.5, 1.0]


def test_retry_policy_never_retries_deterministic_errors() -> None:
    """A schema-style error is raised after exactly one attempt."""
    attempts = {"count": 0}

    def broken() -> str:
        attempts["count"] += 1
        raise ValueError("schema validation failed")

    with pytest.raises(ValueError, match="schema validation failed"):
        call_with_retry(broken, NO_BACKOFF, sleep=lambda _: None)
    assert attempts["count"] == 1


def test_persistent_malformed_model_output_fails_the_run_cleanly() -> None:
    """Model output that never validates ends the run as a model_output error."""
    result = run_graph(adapter=BrokenDraftAdapter())
    assert result["status"] == "error"
    assert result["terminal_reason"].startswith("model_output:")
    assert result["final"] == ""


def test_stuck_loop_ends_as_loop_detected_not_by_exhausting_revisions() -> None:
    """Identical drafts after a failed critique are a loop, not progress.

    The revision budget is set to 10, so only loop detection — not the
    revision budget — can stop this run, and it must stop after the first
    unchanged revision.
    """
    result = run_graph(adapter=UncitedDraftAdapter(), budgets=Budgets(max_revisions=10))
    assert result["status"] == "loop_detected"
    assert "loop_detected" in result["terminal_reason"]
    assert result["final"] == ""
    analyst_visits = [entry for entry in result["trace"] if entry.startswith("analyst")]
    assert len(analyst_visits) == 2
    assert any(event["event"] == "loop_detected" for event in result["events"])


def test_token_budget_stops_the_run_and_publishes_nothing() -> None:
    """Exceeding the token budget ends the run as budget_exceeded."""
    result = run_graph(budgets=Budgets(max_tokens=10))
    assert result["status"] == "budget_exceeded"
    assert "tokens" in result["terminal_reason"]
    assert result["final"] == ""
    assert any(event["event"] == "budget_exceeded" for event in result["events"])


def test_step_budget_stops_the_run_and_publishes_nothing() -> None:
    """Exceeding the step budget ends the run as budget_exceeded."""
    result = run_graph(budgets=Budgets(max_steps=2))
    assert result["status"] == "budget_exceeded"
    assert "steps" in result["terminal_reason"]
    assert result["final"] == ""


def test_wall_clock_budget_stops_the_run_and_publishes_nothing() -> None:
    """A zero-second wall-clock budget is exceeded at the next check."""
    result = run_graph(budgets=Budgets(max_seconds=0.0))
    assert result["status"] == "budget_exceeded"
    assert "wall_clock" in result["terminal_reason"]
    assert result["final"] == ""


def test_budget_stopped_run_checkpoint_stays_inspectable_in_a_new_graph_instance(
    tmp_path: Path,
) -> None:
    """A budget-stopped run's checkpoint can be reopened and inspected."""
    db_path = tmp_path / "budget.sqlite"
    config = {"configurable": {"thread_id": "budgeted"}, "recursion_limit": 25}
    with sqlite_checkpointer(db_path) as saver:
        app = build_graph(checkpointer=saver, budgets=Budgets(max_tokens=10))
        result = app.invoke(initial_state(QUESTION), config)
        assert result["status"] == "budget_exceeded"
    with sqlite_checkpointer(db_path) as saver:
        reopened = build_graph(checkpointer=saver)
        values = reopened.get_state(config).values
    assert values["status"] == "budget_exceeded"
    assert "tokens" in values["terminal_reason"]
    assert values["final"] == ""


def test_unreachable_model_endpoint_fails_the_run_with_a_model_output_error() -> None:
    """An Ollama endpoint that refuses connections ends the run cleanly."""
    adapter = OllamaAdapter(
        base_url="http://127.0.0.1:9",
        model="unreachable-model",
        max_attempts=2,
        retry_policy=RetryPolicy(max_attempts=2, base_delay_seconds=0.0),
    )
    result = run_graph(adapter=adapter)
    assert result["status"] == "error"
    assert result["terminal_reason"].startswith("model_output:")
    assert result["final"] == ""


def test_cli_reports_an_unreachable_model_endpoint_with_exit_code_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI surfaces an unreachable endpoint as exit code 2, not a crash."""
    adapter = OllamaAdapter(
        base_url="http://127.0.0.1:9",
        model="unreachable-model",
        max_attempts=1,
        retry_policy=RetryPolicy(max_attempts=1, base_delay_seconds=0.0),
    )
    monkeypatch.setattr(cli, "build_adapter", lambda settings: adapter)
    code = cli.main(
        [
            QUESTION,
            "--provider",
            "ollama",
            "--db",
            str(tmp_path / "cli.sqlite"),
            "--thread",
            "cli-unreachable",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "model_output" in captured.err
