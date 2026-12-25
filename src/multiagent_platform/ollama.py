"""Ollama model adapter.

Implements the same :class:`~multiagent_platform.models.ModelAdapter`
protocol as the deterministic fake, backed by a local Ollama server's
``/api/chat`` endpoint. The adapter asks the model for JSON and validates
every response through Pydantic schemas before anything reaches the graph:

- ``plan`` and ``search_terms`` retry a bounded number of times, then fall
  back to the deterministic helpers (a plan or a term list is recoverable).
- ``compose`` retries a bounded number of times, then raises
  :class:`~multiagent_platform.models.ModelOutputError`. A synthesis whose
  citations do not resolve is never allowed to enter state silently.

Two different retry concerns are kept separate (Stage 4): the HTTP call
itself is wrapped in the shared backoff policy from
:mod:`multiagent_platform.reliability`, which retries *transient*
transport failures only (timeouts, connection errors, HTTP 5xx) — an
HTTP 4xx is raised immediately. The bounded loops above then handle the
*content* concern: well-delivered responses whose JSON does not validate.

Token usage reported by Ollama (``prompt_eval_count`` + ``eval_count``) is
accumulated on :attr:`OllamaAdapter.usage_tokens`.
"""

from __future__ import annotations

import json

import httpx
from pydantic import BaseModel, Field, ValidationError

from multiagent_platform.models import FakeModelAdapter, ModelOutputError
from multiagent_platform.reliability import RetryPolicy, call_with_retry
from multiagent_platform.state import Evidence

MAX_ATTEMPTS = 3
"""Bounded retries for malformed model output before failing or falling back."""


class _Plan(BaseModel):
    steps: list[str] = Field(min_length=1)


class _Terms(BaseModel):
    terms: list[str] = Field(min_length=1)


class _Sentence(BaseModel):
    text: str = Field(min_length=1)
    citation: str = Field(min_length=1)


class _Draft(BaseModel):
    sentences: list[_Sentence] = Field(min_length=1)


class OllamaAdapter:
    """A real-model adapter speaking to an Ollama server over HTTP."""

    def __init__(
        self,
        base_url: str,
        model: str,
        client: httpx.Client | None = None,
        timeout: float = 300.0,
        max_attempts: int = MAX_ATTEMPTS,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_attempts = max_attempts
        self.usage_tokens = 0
        self._retry_policy = retry_policy or RetryPolicy()
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout)
        self._fallback = FakeModelAdapter()

    def _chat_json(self, prompt: str) -> dict:
        """Send one chat request and return the decoded JSON content."""

        def post() -> httpx.Response:
            response = self._client.post(
                "/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0},
                },
            )
            response.raise_for_status()
            return response

        response = call_with_retry(post, self._retry_policy)
        data = response.json()
        self.usage_tokens += int(data.get("prompt_eval_count", 0)) + int(data.get("eval_count", 0))
        content = data["message"]["content"]
        decoded = json.loads(content)
        if not isinstance(decoded, dict):
            raise ModelOutputError(f"Model returned non-object JSON: {content[:120]}")
        return decoded

    def plan(self, question: str) -> list[str]:
        """Ask the model for a plan; fall back to the fixed plan if it fails."""
        prompt = (
            "You are the supervisor of a research workflow. Reply with JSON only: "
            '{"steps": ["step", ...]} with 3 to 5 short steps for answering '
            f"this question with cited evidence: {question}"
        )
        for _ in range(self.max_attempts):
            try:
                return _Plan.model_validate(self._chat_json(prompt)).steps
            except (httpx.HTTPError, KeyError, ValueError, ValidationError, ModelOutputError):
                continue
        return self._fallback.plan(question)

    def search_terms(self, question: str) -> list[str]:
        """Ask the model for retrieval terms; fall back to word extraction."""
        prompt = (
            "Reply with JSON only: "
            '{"terms": ["term", ...]} listing the 3 to 6 most important '
            f"single content words for searching a corpus about: {question}"
        )
        for _ in range(self.max_attempts):
            try:
                terms = _Terms.model_validate(self._chat_json(prompt)).terms
                return [term.lower() for term in terms]
            except (httpx.HTTPError, KeyError, ValueError, ValidationError, ModelOutputError):
                continue
        return self._fallback.search_terms(question)

    def compose(self, question: str, evidence: list[Evidence]) -> str:
        """Compose a cited synthesis, strictly validated, or raise.

        Every returned sentence carries exactly one citation, and every
        citation must be the id of a note in ``evidence``. Malformed output
        is retried up to ``max_attempts`` times; after that,
        :class:`ModelOutputError` is raised so the run fails cleanly
        instead of putting unvalidated prose into state.
        """
        allowed = {item.note_id for item in evidence}
        catalogue = "\n".join(f"- [{item.note_id}] {item.claim}" for item in evidence)
        prompt = (
            "Write a short synthesis answering the question, using ONLY the "
            "evidence notes below. Reply with JSON only: "
            '{"sentences": [{"text": "one claim sentence", "citation": "note-id"}, ...]}. '
            "Each sentence states one claim from one note and cites that "
            "note's id exactly. Do not invent facts or ids.\n"
            f"Question: {question}\nEvidence:\n{catalogue}"
        )
        last_error: Exception | None = None
        for _ in range(self.max_attempts):
            try:
                draft = _Draft.model_validate(self._chat_json(prompt))
                lines: list[str] = []
                for sentence in draft.sentences:
                    if sentence.citation not in allowed:
                        raise ModelOutputError(
                            f"Citation does not resolve to evidence: {sentence.citation}"
                        )
                    text = sentence.text.strip()
                    if f"[{sentence.citation}]" not in text:
                        text = f"{text} [{sentence.citation}]"
                    lines.append(text)
                return "\n".join(lines)
            except (
                httpx.HTTPError,
                KeyError,
                ValueError,
                ValidationError,
                ModelOutputError,
            ) as exc:
                last_error = exc
                continue
        raise ModelOutputError(
            f"Ollama model {self.model} produced no valid draft in "
            f"{self.max_attempts} attempts: {last_error}"
        )

    def estimate_tokens(self, text: str) -> int:
        """Estimate tokens at roughly four characters per token."""
        return self._fallback.estimate_tokens(text)
