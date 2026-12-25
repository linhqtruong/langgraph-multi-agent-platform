"""Behavior tests for the Stage 3 HTTP API (fake adapter, fully offline)."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from multiagent_platform.api import RunManager, create_app
from multiagent_platform.config import Settings

QUESTION = "How do honey bees survive the winter?"


@pytest.fixture()
def client() -> TestClient:
    """A test client backed by a fresh run manager."""
    return TestClient(create_app(RunManager()))


def wait_for_status(client: TestClient, run_id: str, wanted: str) -> dict:
    """Poll the run snapshot until it reaches ``wanted`` (or time out)."""
    deadline = time.time() + 30
    snapshot: dict = {}
    while time.time() < deadline:
        response = client.get(f"/api/runs/{run_id}")
        assert response.status_code == 200
        snapshot = response.json()
        if snapshot["status"] == wanted:
            return snapshot
        time.sleep(0.1)
    raise AssertionError(f"Run never reached {wanted!r}; last snapshot: {snapshot}")


def start_run(client: TestClient) -> str:
    """Start a fake-adapter run and return its id."""
    response = client.post("/api/runs", json={"question": QUESTION, "provider": "fake"})
    assert response.status_code == 202
    return str(response.json()["run_id"])


def test_health_endpoint_reports_ok(client: TestClient) -> None:
    """The liveness probe answers without touching the graph."""
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_config_lists_providers_by_role_label_without_host_addresses(
    client: TestClient,
) -> None:
    """Provider options carry role labels and model names, never raw hosts."""
    response = client.get("/api/config")
    assert response.status_code == 200
    providers = response.json()["providers"]
    ids = {provider["id"] for provider in providers}
    assert ids == {"fake", "ollama"}
    private_prefix = "192." + "168."
    assert private_prefix not in response.text
    assert "11434" not in response.text


def test_run_pauses_at_the_approval_gate_with_its_payload(client: TestClient) -> None:
    """A started run pauses at the gate and exposes draft + critique."""
    run_id = start_run(client)
    snapshot = wait_for_status(client, run_id, "awaiting_approval")
    assert snapshot["approval"] is not None
    assert snapshot["approval"]["question"] == QUESTION
    assert snapshot["approval"]["draft"]
    assert snapshot["approval"]["citations"]
    assert snapshot["approval"]["critique"]["passed"] is True
    assert snapshot["evidence"]
    assert snapshot["final"] == ""


def test_approving_at_the_gate_publishes_the_final_synthesis(client: TestClient) -> None:
    """Approve resumes the graph and the run ends with a cited final output."""
    run_id = start_run(client)
    wait_for_status(client, run_id, "awaiting_approval")
    response = client.post(f"/api/runs/{run_id}/decision", json={"approved": True})
    assert response.status_code == 200
    snapshot = wait_for_status(client, run_id, "approved")
    assert snapshot["final"]
    assert snapshot["final"] == snapshot["draft"]
    for citation in snapshot["citations"]:
        assert f"[{citation}]" in snapshot["final"]


def test_rejecting_at_the_gate_publishes_nothing(client: TestClient) -> None:
    """Reject ends the run with status rejected and an empty final output."""
    run_id = start_run(client)
    wait_for_status(client, run_id, "awaiting_approval")
    response = client.post(f"/api/runs/{run_id}/decision", json={"approved": False})
    assert response.status_code == 200
    snapshot = wait_for_status(client, run_id, "rejected")
    assert snapshot["final"] == ""


def test_event_stream_reports_node_visits_and_the_gate(client: TestClient) -> None:
    """The SSE stream carries node events for each agent, then the end event."""
    run_id = start_run(client)
    seen_nodes: set[str] = set()
    saw_end = False
    with client.stream("GET", f"/api/runs/{run_id}/events") as stream:
        for line in stream.iter_lines():
            if not line.startswith("data:"):
                continue
            import json

            event = json.loads(line[len("data:") :])
            if event["type"] == "node":
                seen_nodes.add(event["node"])
            if event["type"] == "end":
                assert event["status"] == "awaiting_approval"
                saw_end = True
                break
    assert saw_end
    assert {"supervisor", "researcher", "analyst", "critic"} <= seen_nodes


def test_decision_before_the_gate_is_a_conflict(client: TestClient) -> None:
    """Deciding a run that is not paused at the gate is refused with 409."""
    run_id = start_run(client)
    wait_for_status(client, run_id, "awaiting_approval")
    client.post(f"/api/runs/{run_id}/decision", json={"approved": True})
    wait_for_status(client, run_id, "approved")
    response = client.post(f"/api/runs/{run_id}/decision", json={"approved": True})
    assert response.status_code == 409


def test_unknown_run_is_a_404(client: TestClient) -> None:
    """Unknown run ids are a clean 404, not a 500."""
    response = client.get("/api/runs/does-not-exist")
    assert response.status_code == 404


def test_run_with_a_tiny_token_budget_ends_as_budget_exceeded(
    client: TestClient,
) -> None:
    """A run created with max_tokens=10 stops as budget_exceeded, unpublished."""
    response = client.post(
        "/api/runs",
        json={"question": QUESTION, "provider": "fake", "max_tokens": 10},
    )
    assert response.status_code == 202
    run_id = str(response.json()["run_id"])
    snapshot = wait_for_status(client, run_id, "budget_exceeded")
    assert snapshot["final"] == ""
    assert "tokens" in snapshot["terminal_reason"]
    assert any(event["event"] == "budget_exceeded" for event in snapshot["events"])


def test_unreachable_ollama_endpoint_surfaces_a_clean_error() -> None:
    """A run against a dead model endpoint ends as error with the reason."""
    manager = RunManager(
        Settings(
            provider="ollama",
            ollama_base_url="http://127.0.0.1:9",
            model_name="unreachable-model",
        )
    )
    unreachable_client = TestClient(create_app(manager))
    response = unreachable_client.post(
        "/api/runs", json={"question": QUESTION, "provider": "ollama"}
    )
    assert response.status_code == 202
    run_id = str(response.json()["run_id"])
    snapshot = wait_for_status(unreachable_client, run_id, "error")
    assert snapshot["final"] == ""
    assert "model_output" in (snapshot["error"] or "")
