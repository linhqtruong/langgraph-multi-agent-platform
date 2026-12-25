"""HTTP API for the workflow: run management, SSE trace streaming, approval.

Stage 3 wraps the existing LangGraph graph in a small FastAPI service so the
React approval UI (and any other HTTP client) can drive it. The graph's HITL
contract does not change: the approval node still pauses on
``interrupt({question, draft, citations, critique})`` and resumes with
``Command(resume={"approved": bool})``. This module never edits graph state
directly; a decision is delivered only by resuming the graph.

Streaming uses Server-Sent Events. The event flow is one-way
(server -> client: node visits, token counts, status changes); the only
client -> server messages are ordinary POSTs (start a run, send a decision),
so SSE's plain-HTTP simplicity and EventSource auto-reconnect fit better
than a WebSocket, which would add a bidirectional channel nothing uses.

Runs execute on background threads against a per-run SQLite checkpoint
file, so a paused run is durable exactly as it is for the CLI. The service
is a local development server: it has no authentication (see the README's
limitations) and is not meant to be exposed to a network as-is.

Stage 4: run creation accepts per-run budget overrides
(``max_tokens`` / ``max_steps`` / ``max_seconds`` / ``max_revisions``),
snapshots expose the reliability fields (``steps_used``,
``terminal_reason``, and the structured ``events`` log), and the
reliability terminal statuses (``budget_exceeded``, ``loop_detected``)
are first-class run statuses here, with the reason surfaced as the run's
``error`` text so clients can show why the run stopped.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel, Field

from multiagent_platform.config import (
    Settings,
    budgets_from_settings,
    build_adapter,
    settings_from_env,
)
from multiagent_platform.graph import build_graph, sqlite_checkpointer
from multiagent_platform.reliability import Budgets
from multiagent_platform.state import initial_state

RECURSION_LIMIT = 25
RUNS_DIR = Path(".checkpoints/api")
WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"

TERMINAL_STATUSES = {
    "approved",
    "rejected",
    "failed_critique",
    "budget_exceeded",
    "loop_detected",
    "error",
}


class StartRunRequest(BaseModel):
    """Body of ``POST /api/runs``."""

    question: str = Field(min_length=1)
    provider: str = "fake"
    max_tokens: int | None = Field(default=None, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    max_seconds: float | None = Field(default=None, gt=0)
    max_revisions: int | None = Field(default=None, ge=0)


class DecisionRequest(BaseModel):
    """Body of ``POST /api/runs/{run_id}/decision``."""

    approved: bool


def budgets_for_request(base: Budgets, body: StartRunRequest) -> Budgets:
    """Apply a start-run request's budget overrides to ``base``."""
    overrides: dict[str, Any] = {}
    if body.max_tokens is not None:
        overrides["max_tokens"] = body.max_tokens
    if body.max_steps is not None:
        overrides["max_steps"] = body.max_steps
    if body.max_seconds is not None:
        overrides["max_seconds"] = body.max_seconds
    if body.max_revisions is not None:
        overrides["max_revisions"] = body.max_revisions
    return replace(base, **overrides) if overrides else base


@dataclass
class RunRecord:
    """Server-side bookkeeping for one workflow run."""

    run_id: str
    question: str
    provider: str
    thread_id: str
    db_path: Path
    status: str = "running"
    events: list[dict[str, Any]] = field(default_factory=list)
    approval: dict[str, Any] | None = None
    error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    saver_context: Any = None
    graph: Any = None

    def emit(self, event: dict[str, Any]) -> None:
        """Append an event for SSE subscribers."""
        with self.lock:
            self.events.append(event)

    def snapshot(self) -> dict[str, Any]:
        """Return the run's current user-visible state, read from the graph."""
        state: dict[str, Any] = {}
        if self.graph is not None:
            values = self.graph.get_state(self.config()).values
            state = {
                "question": values.get("question", self.question),
                "plan": values.get("plan", []),
                "evidence": values.get("evidence", []),
                "draft": values.get("draft", ""),
                "citations": values.get("citations", []),
                "critique": values.get("critique"),
                "status": values.get("status", self.status),
                "final": values.get("final", ""),
                "trace": values.get("trace", []),
                "tokens_used": values.get("tokens_used", 0),
                "steps_used": values.get("steps_used", 0),
                "terminal_reason": values.get("terminal_reason", ""),
                "events": values.get("events", []),
            }
        return {
            "run_id": self.run_id,
            "provider": self.provider,
            **state,
            # The record's status is authoritative for API clients: the
            # graph's internal status field still reads "running" while the
            # run is paused at the approval interrupt.
            "status": self.status,
            "approval": self.approval,
            "error": self.error,
        }

    def config(self) -> dict[str, Any]:
        """LangGraph invoke config for this run's thread."""
        return {
            "configurable": {"thread_id": self.thread_id},
            "recursion_limit": RECURSION_LIMIT,
        }


class RunManager:
    """Owns run records and the background threads that drive the graph."""

    def __init__(self, base_settings: Settings | None = None) -> None:
        self._base_settings = base_settings or settings_from_env()
        self._runs: dict[str, RunRecord] = {}
        self._lock = threading.Lock()

    def providers(self) -> list[dict[str, Any]]:
        """Describe the selectable providers without exposing host details."""
        role_label = os.environ.get(
            "MAP_OLLAMA_ROLE_LABEL", "Ollama (server-configured local LLM host)"
        )
        return [
            {
                "id": "fake",
                "label": "Fake adapter (offline, deterministic)",
                "model": None,
            },
            {
                "id": "ollama",
                "label": role_label,
                "model": self._base_settings.model_name,
            },
        ]

    def start(self, question: str, provider: str, budgets: Budgets | None = None) -> RunRecord:
        """Create a run and start driving the graph on a background thread."""
        if provider not in {"fake", "ollama"}:
            raise HTTPException(status_code=422, detail=f"Unknown provider: {provider!r}")
        run_id = uuid.uuid4().hex[:12]
        record = RunRecord(
            run_id=run_id,
            question=question,
            provider=provider,
            thread_id=f"api-{run_id}",
            db_path=RUNS_DIR / f"{run_id}.sqlite",
        )
        settings = Settings(
            provider=provider,
            ollama_base_url=self._base_settings.ollama_base_url,
            model_name=self._base_settings.model_name,
        )
        adapter = build_adapter(settings)
        record.saver_context = sqlite_checkpointer(record.db_path)
        saver = record.saver_context.__enter__()
        record.graph = build_graph(
            checkpointer=saver,
            adapter=adapter,
            budgets=budgets or budgets_from_settings(self._base_settings),
        )
        with self._lock:
            self._runs[run_id] = record
        thread = threading.Thread(
            target=self._drive,
            args=(record, initial_state(question)),
            daemon=True,
        )
        thread.start()
        return record

    def decide(self, run_id: str, approved: bool) -> RunRecord:
        """Resume a paused run with the human decision, via the graph gate."""
        record = self.get(run_id)
        if record.status != "awaiting_approval":
            raise HTTPException(
                status_code=409,
                detail=f"Run {run_id} is not awaiting approval (status: {record.status})",
            )
        record.status = "running"
        record.approval = None
        thread = threading.Thread(
            target=self._drive,
            args=(record, Command(resume={"approved": approved})),
            daemon=True,
        )
        thread.start()
        return record

    def get(self, run_id: str) -> RunRecord:
        """Return a run record or raise 404."""
        with self._lock:
            record = self._runs.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Unknown run: {run_id}")
        return record

    def _drive(self, record: RunRecord, command: Any) -> None:
        """Stream the graph, emitting node events, until it pauses or ends."""
        try:
            for chunk in record.graph.stream(command, record.config(), stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        continue
                    if not isinstance(update, dict):
                        continue
                    record.emit(
                        {
                            "type": "node",
                            "node": node,
                            "trace": update.get("trace", []),
                            "tokens_used": update.get("tokens_used", 0),
                            "events": update.get("events", []),
                        }
                    )
            self._settle(record)
        except Exception as exc:  # surfaced to the client as the run's error state
            record.status = "error"
            record.error = f"{type(exc).__name__}: {exc}"
            record.emit({"type": "status", "status": "error", "error": record.error})

    def _settle(self, record: RunRecord) -> None:
        """After a stream ends, classify the run: paused at the gate, or done."""
        snapshot = record.graph.get_state(record.config())
        interrupts = [
            task.interrupts for task in snapshot.tasks if getattr(task, "interrupts", None)
        ]
        if interrupts:
            record.approval = dict(interrupts[0][0].value)
            record.status = "awaiting_approval"
        else:
            graph_status = snapshot.values.get("status", "")
            record.status = graph_status if graph_status else "error"
            reason = snapshot.values.get("terminal_reason", "")
            if reason:
                # Surface why the run stopped (budget, loop, tool/model
                # error) as the run's error text for API/UI clients.
                record.error = reason
            elif record.status == "error":
                record.error = "Run ended without a status."
        record.emit({"type": "status", "status": record.status})


def create_app(manager: RunManager | None = None) -> FastAPI:
    """Build the FastAPI application around ``manager``."""
    runs = manager or RunManager()
    app = FastAPI(title="Multi-Agent Platform API", version="0.4.0")
    app.state.runs = runs

    @app.get("/api/health")
    def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        """Provider options for the UI (role labels only, never host addresses)."""
        return {"providers": runs.providers()}

    @app.post("/api/runs", status_code=202)
    def start_run(body: StartRunRequest) -> dict[str, Any]:
        """Start a workflow run; it pauses at the approval gate when reached."""
        budgets = budgets_for_request(budgets_from_settings(runs._base_settings), body)
        record = runs.start(body.question, body.provider, budgets=budgets)
        return {"run_id": record.run_id, "status": record.status}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        """Current snapshot of a run, including any approval payload."""
        return runs.get(run_id).snapshot()

    @app.post("/api/runs/{run_id}/decision")
    def decide(run_id: str, body: DecisionRequest) -> dict[str, Any]:
        """Approve or reject at the gate; resumes the graph with the decision."""
        record = runs.decide(run_id, body.approved)
        return {"run_id": record.run_id, "status": record.status}

    @app.get("/api/runs/{run_id}/events")
    def events(run_id: str) -> StreamingResponse:
        """SSE stream of node events and status changes for one run."""
        record = runs.get(run_id)

        def generate() -> Iterator[str]:
            index = 0
            while True:
                with record.lock:
                    pending = record.events[index:]
                    index = len(record.events)
                for event in pending:
                    yield f"data: {json.dumps(event)}\n\n"
                if record.status in TERMINAL_STATUSES | {"awaiting_approval"} and not pending:
                    yield f"data: {json.dumps({'type': 'end', 'status': record.status})}\n\n"
                    return
                time.sleep(0.2)

        return StreamingResponse(generate(), media_type="text/event-stream")

    if WEB_DIST.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")

    return app


app = create_app()
