"""The in-repo MCP server: corpus tools over stdio.

Exposes exactly the researcher's tools — ``search_corpus`` and
``read_note`` — as an MCP (Model Context Protocol) server using the
official Python SDK. Tools return JSON strings so clients parse one
deterministic shape. Run it directly for debugging:

    python -m multiagent_platform.mcp_server

Normal runs never start it by hand: the MCP client gateway spawns it as a
subprocess (see :mod:`multiagent_platform.mcp_client`).
"""

from __future__ import annotations

import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from multiagent_platform.corpus import load_corpus, read_note, search_corpus

CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "corpus"
"""Location of the in-repo sample corpus, relative to the package."""

mcp = FastMCP("multiagent-corpus")
_notes = load_corpus(CORPUS_DIR)


@mcp.tool(name="search_corpus")
def search_corpus_tool(terms: list[str], limit: int = 4) -> str:
    """Search the sample corpus by keyword terms; returns evidence as JSON."""
    results = search_corpus(_notes, terms, limit=limit)
    return json.dumps([item.model_dump() for item in results])


@mcp.tool(name="read_note")
def read_note_tool(note_id: str) -> str:
    """Read one corpus note by id; returns the note as JSON, or ``null``."""
    note = read_note(_notes, note_id)
    if note is None:
        return "null"
    return json.dumps(
        {
            "note_id": note.note_id,
            "title": note.title,
            "claim": note.claim,
            "body": note.body,
        }
    )


def main() -> None:
    """Serve the corpus tools over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
