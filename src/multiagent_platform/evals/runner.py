"""Eval runner: both systems over the golden set, full traces persisted.

One *session* runs a chosen subset of the golden tasks through the
multi-agent workflow and/or the single-agent baseline with one adapter
(fake or Ollama) and writes three artifacts into the session directory:

- ``runs.jsonl`` — one JSON object per run with the full trace: per-step
  node inputs/outputs, every tool call (including allowlist denials),
  the graph's structured ``events`` log, retries as they appear in the
  trace, the critic verdict (multi-agent), token counts, latency,
  terminal status, final output, the deterministic scores, and the MAST
  ``failure_labels`` for failed runs. This file is the research paper's
  reproducibility record; nothing in it is summarized away.
- ``summary.json`` — the aggregate metrics (success rate, citation
  resolution, evidence recall, tokens, latency, label counts).
- ``RESULTS.md`` — the same aggregates rendered for humans.

Design choices, stated plainly:

- The workflow is driven through the in-process
  :class:`~multiagent_platform.tools.LocalToolGateway` wrapped in a
  :class:`~multiagent_platform.evals.recording.RecordingGateway`, not
  the MCP gateway. Retrieval is the identical ``search_corpus``
  function over the identical corpus; only the transport differs, and
  the MCP path is covered by the platform's own test suite. The
  recording wrapper is what makes per-call traces (and denials)
  available at all.
- The human approval gate is auto-approved by the harness and the step
  is recorded as such: the eval measures research quality, not the
  gate, which has its own tests.
- Hosts are recorded by *role* only (``--host-role``); the Ollama base
  URL is never written to an artifact, and the runner refuses to write
  a session whose artifacts contain a private address (see
  ``_assert_no_private_addresses``).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from multiagent_platform.baseline import run_baseline
from multiagent_platform.corpus import CorpusNote, load_corpus
from multiagent_platform.evals.labels import classify_failure
from multiagent_platform.evals.recording import RecordingGateway
from multiagent_platform.evals.scoring import score_run
from multiagent_platform.evals.tasks import EvalTask, load_tasks
from multiagent_platform.graph import CORPUS_DIR, build_graph
from multiagent_platform.models import FakeModelAdapter, ModelAdapter
from multiagent_platform.ollama import OllamaAdapter
from multiagent_platform.state import initial_state
from multiagent_platform.tools import LocalToolGateway

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASKS = REPO_ROOT / "evals" / "tasks.jsonl"
DEFAULT_RESULTS = REPO_ROOT / "evals" / "results"
RECURSION_LIMIT = 25
SYSTEMS = ("multi_agent", "single_agent")


class RegressedFakeAdapter(FakeModelAdapter):
    """A deliberately regressed analyst: compose without citations.

    Simulates the classic prompt regression — the analyst prompt losing
    its "cite every claim" instruction — by returning the same claims
    with the citation markers stripped. Used only by the eval gate's
    self-test (see :mod:`multiagent_platform.evals.gate`) to prove the
    gate fails when synthesis quality regresses. Never a default.
    """

    def compose(self, question: str, evidence: list) -> str:  # type: ignore[override]
        """Compose the fake draft with every citation marker removed."""
        draft = super().compose(question, evidence)
        return re.sub(r"\s*\[[a-z0-9][a-z0-9\-]*\]", "", draft)


def _json_safe(value: Any) -> Any:
    """Return a JSON-serializable rendering of ``value`` (repr fallback)."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        if isinstance(value, dict):
            return {str(key): _json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_json_safe(item) for item in value]
        return repr(value)


def _usage_tokens(adapter: ModelAdapter) -> int | None:
    """Return the adapter's cumulative reported token usage, if it tracks any."""
    usage = getattr(adapter, "usage_tokens", None)
    return int(usage) if isinstance(usage, int) else None


@contextmanager
def _session_adapter(args: argparse.Namespace) -> Iterator[ModelAdapter]:
    """Build the adapter for a session (closing the HTTP client if any)."""
    if args.provider == "ollama":
        adapter = OllamaAdapter(base_url=args.ollama_url, model=args.model)
        try:
            yield adapter
        finally:
            adapter._client.close()
    elif args.regressed_analyst:
        yield RegressedFakeAdapter()
    else:
        yield FakeModelAdapter()


def run_multi_agent(
    task: EvalTask,
    adapter: ModelAdapter,
    notes: list[CorpusNote],
    *,
    session_id: str,
) -> dict[str, Any]:
    """Run the workflow on one task and return its full run record."""
    gateway = RecordingGateway(LocalToolGateway(notes))
    app = build_graph(checkpointer=InMemorySaver(), adapter=adapter, gateway=gateway)
    config: dict[str, Any] = {
        "configurable": {"thread_id": f"{session_id}-{task.id}-multi"},
        "recursion_limit": RECURSION_LIMIT,
    }
    steps: list[dict[str, Any]] = []
    status = "exception"
    terminal_reason = ""
    final_values: dict[str, Any] = {}
    started = time.monotonic()
    usage_before = _usage_tokens(adapter)

    def consume(stream: Iterator[dict[str, Any]]) -> None:
        for chunk in stream:
            for node, update in chunk.items():
                steps.append(
                    {
                        "node": node,
                        "t_offset_seconds": round(time.monotonic() - started, 3),
                        "output": _json_safe(update),
                    }
                )

    try:
        consume(app.stream(initial_state(task.question), config, stream_mode="updates"))
        snapshot = app.get_state(config)
        if snapshot.next:  # paused at the approval interrupt
            steps.append(
                {
                    "node": "approval",
                    "t_offset_seconds": round(time.monotonic() - started, 3),
                    "output": {"decision": "auto-approved by the eval harness"},
                }
            )
            consume(app.stream(Command(resume={"approved": True}), config, stream_mode="updates"))
        final_values = dict(app.get_state(config).values)
        status = str(final_values.get("status", "unknown"))
        terminal_reason = str(final_values.get("terminal_reason", ""))
    except GraphRecursionError as exc:
        terminal_reason = f"recursion_limit: {exc}"
    except Exception as exc:  # the eval records failures; it does not hide them
        terminal_reason = f"{type(exc).__name__}: {exc}"
    latency = time.monotonic() - started
    usage_after = _usage_tokens(adapter)
    return {
        "system": "multi_agent",
        "status": status,
        "terminal_reason": terminal_reason,
        "final": str(final_values.get("final", "")),
        "draft": str(final_values.get("draft", "")),
        "retrieved_ids": [item["note_id"] for item in final_values.get("evidence", [])],
        "citations": list(final_values.get("citations", [])),
        "critique": final_values.get("critique"),
        "revision_count": final_values.get("revision_count", 0),
        "trace": list(final_values.get("trace", [])),
        "events": list(final_values.get("events", [])),
        "steps": steps,
        "tool_calls": gateway.calls,
        "tokens_estimated": final_values.get("tokens_used"),
        "tokens_reported": (
            usage_after - usage_before
            if usage_after is not None and usage_before is not None
            else None
        ),
        "latency_seconds": round(latency, 3),
    }


def run_single_agent(
    task: EvalTask,
    adapter: ModelAdapter,
    notes: list[CorpusNote],
) -> dict[str, Any]:
    """Run the single-agent baseline on one task; same record shape."""
    gateway = RecordingGateway(LocalToolGateway(notes))
    steps: list[dict[str, Any]] = []
    started = time.monotonic()
    usage_before = _usage_tokens(adapter)
    status = "exception"
    terminal_reason = ""
    final = ""
    retrieved_ids: list[str] = []
    try:
        result = run_baseline(task.question, adapter, gateway)
        status = result.status
        terminal_reason = result.error
        final = result.final
        retrieved_ids = [item.note_id for item in result.evidence]
        steps = [
            {"node": "search_terms", "output": {"terms": result.search_terms}},
            {
                "node": "search_corpus",
                "output": {"retrieved_note_ids": retrieved_ids},
            },
            {"node": "compose", "output": {"draft": result.final}},
        ]
        tokens_estimated = adapter.estimate_tokens(
            " ".join(result.search_terms)
        ) + adapter.estimate_tokens(result.final)
    except Exception as exc:  # recorded, like the workflow's failures
        terminal_reason = f"{type(exc).__name__}: {exc}"
        tokens_estimated = None
    latency = time.monotonic() - started
    usage_after = _usage_tokens(adapter)
    return {
        "system": "single_agent",
        "status": status,
        "terminal_reason": terminal_reason,
        "final": final,
        "draft": final,
        "retrieved_ids": retrieved_ids,
        "citations": [],
        "critique": None,
        "revision_count": 0,
        "trace": [],
        "events": [],
        "steps": steps,
        "tool_calls": gateway.calls,
        "tokens_estimated": tokens_estimated,
        "tokens_reported": (
            usage_after - usage_before
            if usage_after is not None and usage_before is not None
            else None
        ),
        "latency_seconds": round(latency, 3),
    }


def finalize_record(
    task: EvalTask,
    record: dict[str, Any],
    notes_by_id: dict[str, CorpusNote],
    *,
    session: dict[str, Any],
) -> dict[str, Any]:
    """Attach scores and failure labels to a raw run record."""
    scores = score_run(
        task,
        status=record["status"],
        final=record["final"],
        retrieved_ids=record["retrieved_ids"],
        notes_by_id=notes_by_id,
    )
    researcher_visits = sum(1 for step in record["steps"] if step.get("node") == "researcher")
    labels = classify_failure(
        task,
        system=record["system"],
        status=record["status"],
        terminal_reason=record["terminal_reason"],
        scores=scores,
        researcher_visits=researcher_visits,
    )
    return {
        "run_id": f"{session['session_id']}-{task.id}-{record['system']}",
        "session_id": session["session_id"],
        "date": session["date"],
        "provider": session["provider"],
        "model": session["model"],
        "host_role": session["host_role"],
        "regressed_analyst": session["regressed_analyst"],
        "task_id": task.id,
        "category": task.category,
        "question": task.question,
        "expected_evidence": task.expected_evidence,
        "distractor_ids": task.distractor_ids,
        "unanswerable": task.unanswerable,
        **record,
        "scores": scores,
        "failure_labels": labels,
    }


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate run records into the summary metrics, per system."""
    summary: dict[str, Any] = {}
    for system in SYSTEMS:
        runs = [record for record in records if record["system"] == system]
        if not runs:
            continue
        cited = sum(record["scores"]["citations_total"] for record in runs)
        resolved = sum(record["scores"]["citations_resolved_to_corpus"] for record in runs)
        label_counts: dict[str, int] = {}
        cluster_counts: dict[str, int] = {}
        for record in runs:
            for label in record["failure_labels"]:
                key = f"{label['cluster']}/{label['mode']}"
                label_counts[key] = label_counts.get(key, 0) + 1
                cluster_counts[label["cluster"]] = cluster_counts.get(label["cluster"], 0) + 1
        by_category: dict[str, Any] = {}
        for category in sorted({record["category"] for record in runs}):
            subset = [record for record in runs if record["category"] == category]
            by_category[category] = {
                "runs": len(subset),
                "successes": sum(1 for record in subset if record["scores"]["success"]),
                "success_rate": _mean(
                    [1.0 if record["scores"]["success"] else 0.0 for record in subset]
                ),
            }
        status_counts: dict[str, int] = {}
        for record in runs:
            status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1
        summary[system] = {
            "runs": len(runs),
            "successes": sum(1 for record in runs if record["scores"]["success"]),
            "success_rate": _mean([1.0 if record["scores"]["success"] else 0.0 for record in runs]),
            "by_category": by_category,
            "citation_resolution_rate": (resolved / cited) if cited else None,
            "mean_evidence_recall": _mean(
                [
                    record["scores"]["evidence_recall"]
                    for record in runs
                    if record["scores"]["evidence_recall"] is not None
                ]
            ),
            "mean_claim_support_rate": _mean(
                [
                    record["scores"]["claim_support_rate"]
                    for record in runs
                    if record["scores"]["claim_support_rate"] is not None
                ]
            ),
            "mean_tokens_estimated": _mean(
                [
                    float(record["tokens_estimated"])
                    for record in runs
                    if record["tokens_estimated"] is not None
                ]
            ),
            "mean_tokens_reported": _mean(
                [
                    float(record["tokens_reported"])
                    for record in runs
                    if record["tokens_reported"] is not None
                ]
            ),
            "mean_latency_seconds": _mean([float(record["latency_seconds"]) for record in runs]),
            "status_counts": status_counts,
            "failure_label_counts": dict(sorted(label_counts.items())),
            "failure_cluster_counts": dict(sorted(cluster_counts.items())),
            "unanswerable_runs": sum(1 for record in runs if record["unanswerable"]),
            "abstentions": sum(
                1 for record in runs if record["unanswerable"] and record["scores"]["abstained"]
            ),
        }
    return summary


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def _num(value: float | None) -> str:
    return "—" if value is None else f"{value:,.1f}"


def render_results_md(
    session: dict[str, Any], summary: dict[str, Any], records: list[dict[str, Any]]
) -> str:
    """Render the human-readable results document for a session."""
    lines = [
        f"# Eval results — {session['session_id']}",
        "",
        f"- Date: {session['date']}",
        f"- Provider: {session['provider']} · Model: {session['model']}",
        f"- Host: {session['host_role']}",
        f"- Tasks: {session['task_count']} · Corpus: {session['corpus_size']} notes",
        f"- Code commit: {session['code_commit']}",
        f"- Regressed analyst variant: {'yes' if session['regressed_analyst'] else 'no'}",
        "",
        "## Headline (this session)",
        "",
        "| System | Success | Citations resolved | Evidence recall | Tokens/task (est.) "
        "| Tokens/task (reported) | Latency/task |",
        "|---|---|---|---|---|---|---|",
    ]
    for system, label in (("multi_agent", "Multi-agent"), ("single_agent", "Single-agent")):
        stats = summary.get(system)
        if stats is None:
            continue
        lines.append(
            f"| {label} | {_pct(stats['success_rate'])} ({stats['successes']}/{stats['runs']}) "
            f"| {_pct(stats['citation_resolution_rate'])} "
            f"| {_pct(stats['mean_evidence_recall'])} "
            f"| {_num(stats['mean_tokens_estimated'])} "
            f"| {_num(stats['mean_tokens_reported'])} "
            f"| {_num(stats['mean_latency_seconds'])}s |"
        )
    lines += [
        "",
        "Tokens (est.) are the adapters' character-based estimates; tokens "
        "(reported) are the model server's own counts and exist only for "
        "Ollama sessions. Claim support is the heuristic lexical-overlap "
        "score defined in the scoring module.",
        "",
        "## Failure labels (MAST clusters)",
        "",
        "| Cluster / mode | Multi-agent | Single-agent |",
        "|---|---|---|",
    ]
    modes = sorted({mode for stats in summary.values() for mode in stats["failure_label_counts"]})
    multi_counts = summary.get("multi_agent", {}).get("failure_label_counts", {})
    single_counts = summary.get("single_agent", {}).get("failure_label_counts", {})
    for mode in modes:
        lines.append(f"| {mode} | {multi_counts.get(mode, 0)} | {single_counts.get(mode, 0)} |")
    lines += [
        "",
        "## Per-task outcomes",
        "",
        "| Task | Category | Multi-agent | Single-agent |",
        "|---|---|---|---|",
    ]
    for task_id in sorted({record["task_id"] for record in records}):
        row = [task_id]
        category = next(record["category"] for record in records if record["task_id"] == task_id)
        row.append(category)
        for system in SYSTEMS:
            match = next(
                (
                    record
                    for record in records
                    if record["task_id"] == task_id and record["system"] == system
                ),
                None,
            )
            if match is None:
                row.append("—")
            elif match["scores"]["success"]:
                row.append("pass")
            else:
                row.append(f"fail ({match['status']})")
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "Full traces for every run — steps, tool calls, events, scores, and "
        "failure labels — are in `runs.jsonl` beside this file.",
        "",
    ]
    return "\n".join(lines)


def _assert_no_private_addresses(out_dir: Path) -> None:
    """Refuse to leave artifacts containing a private LAN address on disk."""
    for path in out_dir.iterdir():
        if path.is_file() and "192.168." in path.read_text(encoding="utf-8"):
            raise RuntimeError(
                f"Eval artifact {path.name} contains a private address; "
                "hosts must be recorded by role only"
            )


def run_session(args: argparse.Namespace) -> Path:
    """Run one eval session and write its artifacts; returns the session dir."""
    tasks = load_tasks(args.tasks)
    if args.task_ids:
        wanted = {item.strip() for item in args.task_ids.split(",") if item.strip()}
        tasks = [task for task in tasks if task.id in wanted]
    if args.limit:
        tasks = tasks[: args.limit]
    notes = load_corpus(CORPUS_DIR)
    notes_by_id = {note.note_id: note for note in notes}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    session: dict[str, Any] = {
        "session_id": args.session_id,
        "date": date.today().isoformat(),
        "provider": args.provider,
        "model": args.model if args.provider == "ollama" else "deterministic fake",
        "host_role": args.host_role,
        "regressed_analyst": bool(args.regressed_analyst),
        "task_count": len(tasks),
        "corpus_size": len(notes),
        "code_commit": commit,
    }
    systems = [item.strip() for item in args.systems.split(",") if item.strip()]
    records: list[dict[str, Any]] = []
    with _session_adapter(args) as adapter:
        for task in tasks:
            for system in systems:
                if system == "multi_agent":
                    raw = run_multi_agent(task, adapter, notes, session_id=args.session_id)
                else:
                    raw = run_single_agent(task, adapter, notes)
                record = finalize_record(task, raw, notes_by_id, session=session)
                records.append(record)
                outcome = "pass" if record["scores"]["success"] else "fail"
                print(
                    f"[{args.session_id}] {task.id} {system}: {outcome} "
                    f"({record['status']}, {record['latency_seconds']}s)",
                    flush=True,
                )
    summary = summarize(records)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runs.jsonl").write_text(
        "".join(json.dumps(record, indent=None) + "\n" for record in records),
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps({"session": session, "summary": summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "RESULTS.md").write_text(
        render_results_md(session, summary, records), encoding="utf-8"
    )
    _assert_no_private_addresses(out_dir)
    return out_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the runner CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--provider", choices=["fake", "ollama"], default="fake")
    parser.add_argument("--model", default="qwen3-vl:8b-instruct")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--host-role", default="offline (deterministic fake adapter)")
    parser.add_argument("--systems", default="multi_agent,single_agent")
    parser.add_argument("--task-ids", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--regressed-analyst",
        action="store_true",
        help="Use the deliberately regressed fake adapter (fake provider only)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run a session from the command line."""
    args = parse_args(argv)
    out_dir = run_session(args)
    print(f"Session artifacts written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
