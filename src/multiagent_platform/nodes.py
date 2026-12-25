"""Graph nodes: supervisor, researcher, analyst, critic, approval.

Each node is built by a factory that receives exactly the capabilities in
that node's tool allowlist (SPEC.md section 4). Nodes return partial state
updates; every structured payload is validated through its Pydantic model
before entering state.

Stage 4 wires the reliability pack into the nodes:

- The **supervisor** checks the run budgets (tokens, steps, wall-clock) at
  every visit; an exhausted budget ends the run with the explicit terminal
  status ``budget_exceeded`` and a ``terminal_reason`` naming the budget.
- The **researcher** calls its tool through the shared retry policy —
  transient failures are retried with backoff (and the attempts land in
  the trace and the structured ``events`` log); an exhausted or
  deterministic tool failure ends the run with status ``error``.
- The **analyst** hashes every draft; the **critic** treats an unchanged
  draft after a failed critique as a loop (``loop_detected``) rather than
  progress, and otherwise enforces the revision budget
  (``failed_critique``). A persistent model-output failure also ends the
  run as ``error`` instead of crashing the graph.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from typing import Any

from langgraph.types import interrupt

from multiagent_platform.corpus import extract_citations
from multiagent_platform.models import ModelAdapter, ModelOutputError
from multiagent_platform.reliability import (
    DEFAULT_RETRY_POLICY,
    Budgets,
    RetryPolicy,
    call_with_retry,
)
from multiagent_platform.state import MAX_REVISIONS, Critique, Evidence, WorkflowState
from multiagent_platform.tools import ToolAccessDenied, ToolGateway

NodeFunc = Callable[[WorkflowState], dict[str, Any]]

TERMINAL_STATUSES = frozenset(
    {"approved", "rejected", "failed_critique", "budget_exceeded", "loop_detected", "error"}
)
"""Statuses after which the supervisor routes the run to END."""


def make_supervisor(adapter: ModelAdapter, budgets: Budgets | None = None) -> NodeFunc:
    """Build the supervisor node: it plans on first visit, then just routes.

    Every visit also checks the run budgets against the accumulated state.
    A violation ends the run cleanly: the status becomes
    ``budget_exceeded``, the reason names the budget, and the checkpoint
    keeps the full state for inspection.
    """
    limits = budgets or Budgets()

    def supervisor(state: WorkflowState) -> dict[str, Any]:
        started_at = state.get("started_at") or time.time()
        steps_used = state.get("steps_used", 0) + 1
        update: dict[str, Any] = {"steps_used": 1}
        if not state.get("started_at"):
            update["started_at"] = started_at
        violation = limits.check(
            tokens_used=state.get("tokens_used", 0),
            steps_used=steps_used,
            elapsed_seconds=time.time() - started_at,
        )
        if violation is not None:
            reason = f"budget_exceeded: {violation}"
            update.update(
                {
                    "status": "budget_exceeded",
                    "terminal_reason": reason,
                    "trace": [f"supervisor: budget exceeded ({violation})"],
                    "events": [
                        {
                            "event": "budget_exceeded",
                            "detail": violation,
                            "tokens_used": state.get("tokens_used", 0),
                            "steps_used": steps_used,
                        }
                    ],
                }
            )
            return update
        if state.get("plan"):
            update["trace"] = ["supervisor"]
            return update
        plan = adapter.plan(state["question"])
        update.update(
            {
                "plan": plan,
                "trace": ["supervisor: planned"],
                "tokens_used": adapter.estimate_tokens(" ".join(plan)),
            }
        )
        return update

    return supervisor


def route_after_supervisor(state: WorkflowState) -> str:
    """Return the next node name for the supervisor's conditional edge."""
    if state.get("status") in TERMINAL_STATUSES:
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


def make_researcher(
    adapter: ModelAdapter,
    gateway: ToolGateway,
    retry_policy: RetryPolicy | None = None,
) -> NodeFunc:
    """Build the researcher node.

    The researcher never touches the corpus directly: it calls
    ``search_corpus`` through the tool gateway (MCP by default), which
    enforces its allowlist (SPEC.md section 4). Transient tool failures
    are retried with backoff under ``retry_policy``; allowlist denials are
    programming errors and propagate immediately, and any other exhausted
    failure ends the run with an explicit ``error`` status.
    """
    policy = retry_policy or DEFAULT_RETRY_POLICY

    def researcher(state: WorkflowState) -> dict[str, Any]:
        terms = adapter.search_terms(state["question"])
        retry_trace: list[str] = []
        retry_events: list[dict[str, Any]] = []

        def on_retry(attempt: int, exc: BaseException, delay: float) -> None:
            retry_trace.append(
                f"researcher: search_corpus attempt {attempt} failed "
                f"({type(exc).__name__}); retrying in {delay:g}s"
            )
            retry_events.append(
                {
                    "event": "tool_retry",
                    "tool": "search_corpus",
                    "attempt": attempt,
                    "error": f"{type(exc).__name__}: {exc}",
                    "delay_seconds": delay,
                }
            )

        try:
            evidence = call_with_retry(
                lambda: gateway.search_corpus("researcher", terms),
                policy,
                on_retry=on_retry,
            )
        except ToolAccessDenied:
            raise
        except Exception as exc:
            reason = (
                f"tool_error: search_corpus failed after "
                f"{len(retry_trace) + 1} attempt(s): {type(exc).__name__}: {exc}"
            )
            return {
                "status": "error",
                "terminal_reason": reason,
                "trace": [*retry_trace, f"researcher: tool error — {exc}"],
                "events": [*retry_events, {"event": "run_error", "detail": reason}],
            }
        tokens = sum(adapter.estimate_tokens(item.claim) for item in evidence)
        return {
            "evidence": [item.model_dump() for item in evidence],
            "trace": [*retry_trace, f"researcher: {len(evidence)} notes retrieved"],
            "tokens_used": tokens,
            "events": retry_events,
        }

    return researcher


def make_analyst(adapter: ModelAdapter) -> NodeFunc:
    """Build the analyst node: drafts a cited synthesis from state evidence.

    A persistent :class:`ModelOutputError` from the adapter ends the run
    with status ``error`` and the reason recorded, rather than crashing
    the graph with an unhandled exception.
    """

    def analyst(state: WorkflowState) -> dict[str, Any]:
        evidence = [Evidence.model_validate(item) for item in state.get("evidence", [])]
        try:
            draft = adapter.compose(state["question"], evidence)
        except ModelOutputError as exc:
            reason = f"model_output: {exc}"
            return {
                "status": "error",
                "terminal_reason": reason,
                "trace": ["analyst: model output error"],
                "events": [{"event": "run_error", "detail": reason}],
            }
        digest = hashlib.sha256(draft.encode("utf-8")).hexdigest()
        unchanged = state.get("unchanged_drafts", 0) + 1 if digest == state.get("draft_hash") else 0
        update: dict[str, Any] = {
            "draft": draft,
            "draft_hash": digest,
            "unchanged_drafts": unchanged,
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


def make_critic(max_revisions: int = MAX_REVISIONS) -> NodeFunc:
    """Build the critic node: mechanical citation verification, no model.

    On a failed verdict the run ends in one of two explicit ways: if the
    analyst's latest draft is byte-identical to the previous one, no
    progress is being made and the run stops as ``loop_detected``;
    otherwise, once the revision budget is exhausted, it stops as
    ``failed_critique``.
    """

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
        if not verdict.passed and state.get("unchanged_drafts", 0) >= 1:
            reason = (
                "loop_detected: the analyst produced an unchanged draft "
                "after a failed critique; no progress between revisions"
            )
            update.update(
                {
                    "status": "loop_detected",
                    "terminal_reason": reason,
                    "trace": [
                        f"critic: {'passed' if verdict.passed else 'failed'}",
                        "critic: loop detected (draft unchanged after revision)",
                    ],
                    "events": [{"event": "loop_detected", "detail": reason}],
                }
            )
        elif not verdict.passed and state.get("revision_count", 0) >= max_revisions:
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
