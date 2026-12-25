"""Adapter contract and malformed-output behavior for both adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from multiagent_platform.corpus import extract_citations
from multiagent_platform.models import FakeModelAdapter, ModelOutputError
from multiagent_platform.ollama import OllamaAdapter
from multiagent_platform.state import Evidence

EVIDENCE = [
    Evidence(
        note_id="winter-cluster",
        title="The winter cluster",
        claim="Bees cluster around the queen and shiver to generate heat.",
        excerpt="...",
        score=3.0,
    ),
    Evidence(
        note_id="honey-stores",
        title="Honey stores",
        claim="A colony eats stored honey through the winter.",
        excerpt="...",
        score=2.0,
    ),
]
QUESTION = "How do honey bees survive the winter?"
GOOD_DRAFT = {
    "sentences": [
        {"text": "Bees cluster and shiver to generate heat", "citation": "winter-cluster"},
        {"text": "A colony eats stored honey through winter", "citation": "honey-stores"},
    ]
}


def chat_response(payload: object) -> httpx.Response:
    """Build one fake Ollama /api/chat response carrying ``payload`` as JSON."""
    content = payload if isinstance(payload, str) else json.dumps(payload)
    return httpx.Response(
        200,
        json={
            "message": {"role": "assistant", "content": content},
            "prompt_eval_count": 11,
            "eval_count": 7,
        },
    )


def scripted_adapter(responses: list[object]) -> tuple[OllamaAdapter, list[int]]:
    """An OllamaAdapter whose HTTP layer replays ``responses`` for compose.

    Plan and search-term requests (recognised by their JSON markers) get
    fixed valid answers; every other request is a compose call and replays
    the scripted responses in order. The returned list counts compose
    calls only.
    """
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode()
        if '"steps"' in body:
            return chat_response({"steps": ["retrieve", "draft", "verify", "approve"]})
        if '"terms"' in body:
            return chat_response({"terms": ["honey", "bees"]})
        calls.append(1)
        return chat_response(responses[min(len(calls) - 1, len(responses) - 1)])

    client = httpx.Client(
        base_url="http://ollama.test:11434", transport=httpx.MockTransport(handler)
    )
    return OllamaAdapter("http://ollama.test:11434", "test-model", client=client), calls


def test_fake_and_ollama_adapters_satisfy_the_contract() -> None:
    """Both adapters return the shapes the workflow depends on."""
    ollama, _ = scripted_adapter([GOOD_DRAFT])
    for adapter in (FakeModelAdapter(), ollama):
        plan = adapter.plan(QUESTION)
        assert plan and all(isinstance(step, str) for step in plan)
        terms = adapter.search_terms(QUESTION)
        assert terms and all(isinstance(term, str) for term in terms)
        draft = adapter.compose(QUESTION, EVIDENCE)
        cited = extract_citations(draft)
        assert cited, "the draft must carry citations"
        assert set(cited) <= {item.note_id for item in EVIDENCE}
        assert adapter.estimate_tokens(draft) > 0


def test_ollama_compose_retries_malformed_output_then_succeeds() -> None:
    """One garbage response is retried; the next valid draft is used."""
    ollama, calls = scripted_adapter(["this is not json", GOOD_DRAFT])
    draft = ollama.compose(QUESTION, EVIDENCE)
    assert "[winter-cluster]" in draft
    assert len(calls) == 2
    assert ollama.usage_tokens == 2 * (11 + 7)


def test_ollama_compose_fails_cleanly_after_bounded_retries() -> None:
    """Persistent garbage raises ModelOutputError after max_attempts calls."""
    ollama, calls = scripted_adapter(["still not json"])
    with pytest.raises(ModelOutputError):
        ollama.compose(QUESTION, EVIDENCE)
    assert len(calls) == ollama.max_attempts


def test_ollama_compose_rejects_citations_outside_the_evidence() -> None:
    """A draft citing an invented note id is malformed and must not pass."""
    bad = {"sentences": [{"text": "Bees use tiny heaters", "citation": "invented-note"}]}
    ollama, calls = scripted_adapter([bad])
    with pytest.raises(ModelOutputError):
        ollama.compose(QUESTION, EVIDENCE)
    assert len(calls) == ollama.max_attempts
