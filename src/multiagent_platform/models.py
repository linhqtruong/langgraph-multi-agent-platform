"""Model adapters.

Every agent talks to a model through the :class:`ModelAdapter` protocol, so
the workflow never depends on a vendor. Stage 1 ships
:class:`FakeModelAdapter`: a deterministic, offline adapter that needs no API
key and no network, which makes the whole workflow runnable and testable
anywhere. Stage 2 adds :class:`~multiagent_platform.ollama.OllamaAdapter`,
a real local-model adapter implementing the same protocol.
"""

from __future__ import annotations

import re
from typing import Protocol

from multiagent_platform.state import Evidence

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "their",
        "they",
        "through",
        "to",
        "what",
        "when",
        "why",
        "winter",
    }
)
# Note: "winter" is excluded from search terms because nearly every note in
# the bee corpus mentions it; it carries no retrieval signal there.


class ModelOutputError(RuntimeError):
    """Raised when a model produces no schema-valid output within the
    bounded retry limit, so the run fails cleanly instead of putting
    unvalidated output into state."""


class ModelAdapter(Protocol):
    """The model operations the workflow depends on."""

    def plan(self, question: str) -> list[str]:
        """Return an ordered plan for answering ``question``."""
        ...

    def search_terms(self, question: str) -> list[str]:
        """Return the retrieval terms for ``question``."""
        ...

    def compose(self, question: str, evidence: list[Evidence]) -> str:
        """Compose a cited synthesis draft from ``evidence``."""
        ...

    def estimate_tokens(self, text: str) -> int:
        """Estimate the token count of ``text`` for budget accounting."""
        ...


class FakeModelAdapter:
    """Deterministic offline adapter: same input, same output, no network."""

    def plan(self, question: str) -> list[str]:
        """Return the fixed four-step plan for the workflow."""
        return [
            f"Retrieve evidence for: {question}",
            "Draft a synthesis in which every claim carries a citation.",
            "Verify every citation against the retrieved evidence.",
            "Pause for human approval before finalizing.",
        ]

    def search_terms(self, question: str) -> list[str]:
        """Extract content words from the question as retrieval terms."""
        words = re.findall(r"[a-z]+", question.lower())
        return [word for word in words if word not in _STOPWORDS]

    def compose(self, question: str, evidence: list[Evidence]) -> str:
        """Compose one cited claim sentence per evidence note."""
        return "\n".join(f"{item.claim} [{item.note_id}]" for item in evidence)

    def estimate_tokens(self, text: str) -> int:
        """Estimate tokens at roughly four characters per token."""
        return max(1, len(text) // 4)
