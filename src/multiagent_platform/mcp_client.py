"""The MCP client gateway: agent tool calls that go through MCP.

:class:`McpToolGateway` implements the same allowlist-enforced interface
as :class:`~multiagent_platform.tools.LocalToolGateway`, but each allowed
call is executed by spawning the in-repo MCP server
(:mod:`multiagent_platform.mcp_server`) as a stdio subprocess and calling
the tool through a real MCP client session. The allowlist check happens
first, in this process, so a denied call never reaches the server.

Failures are classified for the Stage 4 retry policy: a call that exceeds
``timeout`` raises :class:`~multiagent_platform.tools.ToolTimeoutError`,
transport failures raise
:class:`~multiagent_platform.tools.TransientToolError` (both retryable),
and a tool that reports an error raises
:class:`~multiagent_platform.tools.ToolError` (deterministic — the caller
must not retry it).
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from multiagent_platform.corpus import CorpusNote
from multiagent_platform.state import Evidence
from multiagent_platform.tools import (
    ToolError,
    ToolTimeoutError,
    TransientToolError,
    ensure_allowed,
)

DEFAULT_TOOL_TIMEOUT = 30.0
"""Seconds a single MCP tool call may run before it counts as timed out."""


class McpToolGateway:
    """Tool gateway that calls the corpus MCP server over stdio."""

    def __init__(
        self,
        server_command: list[str] | None = None,
        timeout: float = DEFAULT_TOOL_TIMEOUT,
    ) -> None:
        self._server_command = server_command or [
            sys.executable,
            "-m",
            "multiagent_platform.mcp_server",
        ]
        self._timeout = timeout

    def _call_tool(self, tool: str, arguments: dict[str, Any]) -> str:
        """Call one MCP tool in a fresh stdio session; return its text."""

        async def run() -> Any:
            params = StdioServerParameters(
                command=self._server_command[0], args=self._server_command[1:]
            )
            try:
                async with stdio_client(params) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        try:
                            return await asyncio.wait_for(
                                session.call_tool(tool, arguments),
                                timeout=self._timeout,
                            )
                        except TimeoutError as exc:
                            raise ToolTimeoutError(
                                f"MCP tool {tool!r} exceeded its {self._timeout:g}s timeout"
                            ) from exc
            except ToolTimeoutError:
                raise
            except Exception as exc:
                raise TransientToolError(f"MCP transport failure calling {tool!r}: {exc}") from exc

        result = asyncio.run(run())
        texts = [block.text for block in result.content if getattr(block, "type", "") == "text"]
        if result.isError or not texts:
            raise ToolError(f"MCP tool {tool!r} failed: {result.content!r}")
        return texts[0]

    def search_corpus(self, agent: str, terms: list[str], limit: int = 4) -> list[Evidence]:
        """Search the corpus through MCP after an allowlist check."""
        ensure_allowed(agent, "search_corpus")
        payload = json.loads(self._call_tool("search_corpus", {"terms": terms, "limit": limit}))
        return [Evidence.model_validate(item) for item in payload]

    def read_note(self, agent: str, note_id: str) -> CorpusNote | None:
        """Read one note through MCP after an allowlist check."""
        ensure_allowed(agent, "read_note")
        payload = json.loads(self._call_tool("read_note", {"note_id": note_id}))
        if payload is None:
            return None
        return CorpusNote(
            note_id=payload["note_id"],
            title=payload["title"],
            claim=payload["claim"],
            body=payload["body"],
        )
