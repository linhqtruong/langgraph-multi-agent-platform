"""Graph nodes: supervisor, researcher, analyst, critic, approval.

Each node is built by a factory that receives exactly the capabilities in
that node's tool allowlist (SPEC.md section 4). Nodes return partial state
updates; every structured payload is validated through its Pydantic model
before entering state.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.types import interrupt

from multiagent_platform.corpus import extract_citations
from multiagent_platform.models import ModelAdapter
from multiagent_platform.state import MAX_REVISIONS, Critique, Evidence, WorkflowState
from multiagent_platform.tools import ToolGateway

NodeFunc = Callable[[WorkflowState], dict[str, Any]]


def make_supervisor(adapter: ModelAdapter) -> NodeFunc:
    """Build the supervisor node: it plans on first visit, then just routes."""

    def supervisor(state: WorkflowState) -> dict[str, Any]:
        if state.get("plan"):
            return {"trace": ["supervisor"]}
        plan = adapter.plan(state["question"])
        return {
            "plan": plan,
            "trace": ["supervisor: planned"],
            "tokens_used": adapter.estimate_tokens(" ".join(plan)),
        }

    return supervisor


def route_after_supervisor(state: WorkflowState) -> str:
    """Return the next node name for the supervisor's conditional edge."""
    if state.get("status") in {"approved", "rejected", "failed_critique"}:
        return "end"
    if not state.get("evidence"):
        return "researcher"
    if not state.get("draft"):
        return "analyst"
    if state.get("critique") is None:
        return "critic"
    critique = Critique.model_validate(state["critique"])
    if not critique.passed:
        return "analyst"
    return "approval"


def make_researcher(adapter: ModelAdapter, gateway: ToolGateway) -> NodeFunc:
    """Build the researcher node.

    The researcher never touches the corpus directly: it calls
    ``search_corpus`` through the tool gateway (MCP by default), which
    enforces its allowlist (SPEC.md section 4).
    """

    def researcher(state: WorkflowState) -> dict[str, Any]:
        terms = adapter.search_terms(state["question"])
        evidence = gateway.search_corpus("researcher", terms)
        tokens = sum(adapter.estimate_tokens(item.claim) for item in evidence)
        return {
            "evidence": [item.model_dump() for item in evidence],
            "trace": [f"researcher: {len(evidence)} notes retrieved"],
            "tokens_used": tokens,
        }

    return researcher


def make_analyst(adapter: ModelAdapter) -> NodeFunc:
    """Build the analyst node: drafts a cited synthesis from state evidence."""

    def analyst(state: WorkflowState) -> dict[str, Any]:
        evidence = [Evidence.model_validate(item) for item in state.get("evidence", [])]
        draft = adapter.compose(state["question"], evidence)
        update: dict[str, Any] = {
            "draft": draft,
            "citations": extract_citations(draft),
            "critique": None,
            "trace": ["analyst: draft composed"],
            "tokens_used": adapter.estimate_tokens(draft),
        }
        critique = state.get("critique")
        if critique is not None and not Critique.model_validate(critique).passed:
            update["revision_count"] = state.get("revision_count", 0) + 1
            update["trace"] = ["analyst: revision after failed critique"]
        return update

    return analyst


def make_critic() -> NodeFunc:
    """Build the critic node: mechanical citation verification, no model."""

    def critic(state: WorkflowState) -> dict[str, Any]:
        evidence_ids = {item["note_id"] for item in state.get("evidence", [])}
        claims = [line.strip() for line in state.get("draft", "").splitlines() if line.strip()]
        issues: list[str] = []
        for claim in claims:
            cited = extract_citations(claim)
            if not cited:
                issues.append(f"Claim carries no citation: {claim[:60]}")
            for note_id in cited:
                if note_id not in evidence_ids:
                    issues.append(f"Citation does not resolve to evidence: [{note_id}]")
        if not claims:
            issues.append("Draft is empty.")
        verdict = Critique(passed=not issues, issues=issues, checked_claims=len(claims))
        update: dict[str, Any] = {
            "critique": verdict.model_dump(),
            "trace": [f"critic: {'passed' if verdict.passed else 'failed'}"],
        }
        if not verdict.passed and state.get("revision_count", 0) >= MAX_REVISIONS:
            update["status"] = "failed_critique"
        return update

    return critic


def approval_node(state: WorkflowState) -> dict[str, Any]:
    """Pause for a human decision via LangGraph's interrupt mechanism.

    Side-effect free before the interrupt call: on resume LangGraph re-runs
    this node from its start, and the resumed value arrives as the return
    value of ``interrupt()``.
    """
    decision = interrupt(
        {
            "question": state["question"],
            "draft": state.get("draft", ""),
            "citations": state.get("citations", []),
            "critique": state.get("critique"),
        }
    )
    approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
    if approved:
        return {
            "status": "approved",
            "final": state.get("draft", ""),
            "trace": ["approval: approved by human"],
        }
    return {"status": "rejected", "final": "", "trace": ["approval: rejected by human"]}
