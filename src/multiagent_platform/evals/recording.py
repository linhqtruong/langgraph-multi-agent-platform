"""A tool gateway wrapper that records every call for the eval trace.

Paper requirement (Stage 5): every eval run of both systems must persist
its full trace, including tool calls *and allowlist denials*. The graph's
own state carries the human-readable trace and the structured ``events``
log, but individual tool calls are only visible at the gateway. This
wrapper sits between the agent (the workflow's researcher, or the
baseline) and a real gateway, records each call with its arguments and
outcome, and passes everything through unchanged — a denied call is
recorded with ``allowed: false`` and the denial is re-raised, never
swallowed.
"""

from __future__ import annotations

import time
from typing import Any

from multiagent_platform.corpus import CorpusNote
from multiagent_platform.state import Evidence
from multiagent_platform.tools import ToolAccessDenied, ToolGateway


class RecordingGateway:
    """Wrap a :class:`ToolGateway` and record calls in :attr:`calls`."""

    def __init__(self, inner: ToolGateway) -> None:
        self._inner = inner
        self.calls: list[dict[str, Any]] = []

    def search_corpus(self, agent: str, terms: list[str], limit: int = 4) -> list[Evidence]:
        """Search through the inner gateway, recording the call."""
        started = time.monotonic()
        try:
            result = self._inner.search_corpus(agent, terms, limit=limit)
        except ToolAccessDenied as exc:
            self._record(
                agent,
                "search_corpus",
                {"terms": terms, "limit": limit},
                started,
                allowed=False,
                error=str(exc),
            )
            raise
        except Exception as exc:
            self._record(
                agent,
                "search_corpus",
                {"terms": terms, "limit": limit},
                started,
                allowed=True,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        self._record(
            agent,
            "search_corpus",
            {"terms": terms, "limit": limit},
            started,
            allowed=True,
            result_note_ids=[item.note_id for item in result],
        )
        return result

    def read_note(self, agent: str, note_id: str) -> CorpusNote | None:
        """Read a note through the inner gateway, recording the call."""
        started = time.monotonic()
        try:
            result = self._inner.read_note(agent, note_id)
        except ToolAccessDenied as exc:
            self._record(
                agent, "read_note", {"note_id": note_id}, started, allowed=False, error=str(exc)
            )
            raise
        except Exception as exc:
            self._record(
                agent,
                "read_note",
                {"note_id": note_id},
                started,
                allowed=True,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        self._record(
            agent,
            "read_note",
            {"note_id": note_id},
            started,
            allowed=True,
            result_note_ids=[note_id] if result is not None else [],
        )
        return result

    def _record(
        self,
        agent: str,
        tool: str,
        arguments: dict[str, Any],
        started: float,
        *,
        allowed: bool,
        result_note_ids: list[str] | None = None,
        error: str = "",
    ) -> None:
        self.calls.append(
            {
                "agent": agent,
                "tool": tool,
                "arguments": arguments,
                "allowed": allowed,
                "result_note_ids": result_note_ids or [],
                "error": error,
                "latency_seconds": round(time.monotonic() - started, 4),
            }
        )
