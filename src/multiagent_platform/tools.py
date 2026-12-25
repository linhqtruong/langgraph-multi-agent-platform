"""The tool layer: per-agent allowlists and gateways to the corpus tools.

Every tool call in the workflow goes through a gateway, and every gateway
enforces the allowlist from SPEC.md section 4 *before* the tool runs:

- ``researcher`` may call ``search_corpus`` and ``read_note``
- ``critic`` may call ``read_note``
- every other agent may call nothing

Two gateways implement the same interface. :class:`LocalToolGateway` calls
the corpus functions directly (used by unit tests and for custom in-memory
corpora). :class:`~multiagent_platform.mcp_client.McpToolGateway` calls the
same tools through the in-repo MCP server and is the default for the real
workflow (see :mod:`multiagent_platform.graph`).

Tool failures are classified for the Stage 4 retry policy (see
:mod:`multiagent_platform.reliability`): :class:`TransientToolError` (and
its subclass :class:`ToolTimeoutError`) may be retried with backoff;
anything else — including :class:`ToolAccessDenied` — is deterministic and
must not be retried.
"""

from __future__ import annotations

from typing import Protocol

from multiagent_platform.corpus import CorpusNote, read_note, search_corpus
from multiagent_platform.state import Evidence

AGENT_TOOLS: dict[str, frozenset[str]] = {
    "supervisor": frozenset(),
    "researcher": frozenset({"search_corpus", "read_note"}),
    "analyst": frozenset(),
    "critic": frozenset({"read_note"}),
    "approval": frozenset(),
    # The Stage 5 single-agent baseline retrieves through the same tools
    # as the researcher; it is a comparator, not a workflow node.
    "baseline": frozenset({"search_corpus", "read_note"}),
}
"""Per-agent tool allowlists (SPEC.md section 4)."""


class ToolAccessDenied(PermissionError):
    """Raised when an agent calls a tool that is not on its allowlist."""


class ToolError(RuntimeError):
    """A tool call failed; the workflow reports it as a run error."""


class TransientToolError(ToolError):
    """A tool failure that may succeed on retry (transport, server busy)."""


class ToolTimeoutError(TransientToolError):
    """A tool call exceeded its time budget."""


def ensure_allowed(agent: str, tool: str) -> None:
    """Raise :class:`ToolAccessDenied` unless ``agent`` may call ``tool``."""
    allowed = AGENT_TOOLS.get(agent, frozenset())
    if tool not in allowed:
        raise ToolAccessDenied(
            f"Agent {agent!r} may not call tool {tool!r} (allowlist: {sorted(allowed)})"
        )


class ToolGateway(Protocol):
    """The tool operations agents may use, allowlist-enforced."""

    def search_corpus(self, agent: str, terms: list[str], limit: int = 4) -> list[Evidence]:
        """Search the corpus on behalf of ``agent``."""
        ...

    def read_note(self, agent: str, note_id: str) -> CorpusNote | None:
        """Read one corpus note on behalf of ``agent``."""
        ...


class LocalToolGateway:
    """Gateway that calls the corpus functions in-process."""

    def __init__(self, notes: list[CorpusNote]) -> None:
        self._notes = notes

    def search_corpus(self, agent: str, terms: list[str], limit: int = 4) -> list[Evidence]:
        """Search the local corpus after an allowlist check."""
        ensure_allowed(agent, "search_corpus")
        return search_corpus(self._notes, terms, limit=limit)

    def read_note(self, agent: str, note_id: str) -> CorpusNote | None:
        """Read one local note after an allowlist check."""
        ensure_allowed(agent, "read_note")
        return read_note(self._notes, note_id)
