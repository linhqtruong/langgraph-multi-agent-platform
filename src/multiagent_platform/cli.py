"""Command-line demo for the workflow.

Runs the full graph end to end against the sample corpus. The default
model provider is the deterministic fake adapter: no API key, no network.
Set ``MODEL_PROVIDER=ollama`` (or pass ``--provider ollama``) to run the
same graph against a real local model; ``OLLAMA_BASE_URL`` and
``MODEL_NAME`` pick the server and model. By default the CLI prints the
approval payload at the human gate and auto-approves, so the demo
completes in one command. ``--stop-at-approval`` leaves the run paused in
the checkpoint store; a later invocation with ``--resume`` (and
``--approve`` or ``--reject``) on the same ``--thread`` completes it, even
in a different process. Checkpoints go to SQLite by default, or to
Postgres with ``CHECKPOINT_BACKEND=postgres``.

Stage 4 budgets are configurable from the command line
(``--max-tokens``, ``--max-steps``, ``--max-seconds``,
``--max-revisions``) or the ``BUDGET_*`` environment variables. Exit
codes: 0 = approved (or cleanly paused/rejected at the gate),
2 = the run ended in an error state (for example the model endpoint was
unreachable), 3 = the run stopped on a reliability limit
(``budget_exceeded``, ``loop_detected``, or ``failed_critique``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from langgraph.types import Command

from multiagent_platform.config import (
    Settings,
    budgets_from_settings,
    build_adapter,
    settings_from_env,
)
from multiagent_platform.graph import build_graph, postgres_checkpointer, sqlite_checkpointer
from multiagent_platform.models import ModelOutputError
from multiagent_platform.ollama import OllamaAdapter
from multiagent_platform.state import initial_state

DEFAULT_QUESTION = "How do honey bees survive the winter?"
DEFAULT_DB = Path(".checkpoints/demo.sqlite")
RECURSION_LIMIT = 25

LIMIT_STATUSES = {"budget_exceeded", "loop_detected", "failed_critique"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite checkpoint file")
    parser.add_argument("--thread", default="demo", help="Checkpoint thread id")
    parser.add_argument("--provider", help="Model provider: fake or ollama (env MODEL_PROVIDER)")
    parser.add_argument("--model", help="Model name for the ollama provider (env MODEL_NAME)")
    parser.add_argument("--ollama-url", help="Ollama base URL (env OLLAMA_BASE_URL)")
    parser.add_argument("--checkpoint-backend", help="sqlite or postgres (env CHECKPOINT_BACKEND)")
    parser.add_argument("--postgres-dsn", help="Postgres DSN (env POSTGRES_DSN)")
    parser.add_argument("--max-tokens", type=int, help="Token budget (env BUDGET_MAX_TOKENS)")
    parser.add_argument("--max-steps", type=int, help="Step budget (env BUDGET_MAX_STEPS)")
    parser.add_argument(
        "--max-seconds", type=float, help="Wall-clock budget (env BUDGET_MAX_SECONDS)"
    )
    parser.add_argument(
        "--max-revisions", type=int, help="Revision budget (env BUDGET_MAX_REVISIONS)"
    )
    parser.add_argument(
        "--stop-at-approval",
        action="store_true",
        help="Leave the run paused at the human approval gate",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume a paused run on the same --thread"
    )
    decision = parser.add_mutually_exclusive_group()
    decision.add_argument("--approve", action="store_true", help="Approve when resuming")
    decision.add_argument("--reject", action="store_true", help="Reject when resuming")
    return parser.parse_args(argv)


def resolve_settings(args: argparse.Namespace) -> Settings:
    """Merge environment settings with any CLI overrides."""
    settings = settings_from_env()
    overrides: dict[str, Any] = {}
    if args.provider:
        overrides["provider"] = args.provider
    if args.model:
        overrides["model_name"] = args.model
    if args.ollama_url:
        overrides["ollama_base_url"] = args.ollama_url
    if args.checkpoint_backend:
        overrides["checkpoint_backend"] = args.checkpoint_backend
    if args.postgres_dsn:
        overrides["postgres_dsn"] = args.postgres_dsn
    if args.max_tokens is not None:
        overrides["budget_max_tokens"] = args.max_tokens
    if args.max_steps is not None:
        overrides["budget_max_steps"] = args.max_steps
    if args.max_seconds is not None:
        overrides["budget_max_seconds"] = args.max_seconds
    if args.max_revisions is not None:
        overrides["budget_max_revisions"] = args.max_revisions
    return replace(settings, **overrides) if overrides else settings


@contextmanager
def checkpointer_for(settings: Settings, db_path: Path) -> Iterator[object]:
    """Yield the checkpointer selected by ``settings.checkpoint_backend``."""
    if settings.checkpoint_backend == "postgres":
        with postgres_checkpointer(settings.postgres_dsn) as saver:
            yield saver
    else:
        with sqlite_checkpointer(db_path) as saver:
            yield saver


def print_result(result: dict[str, Any]) -> None:
    """Print the node-visit trace and the final synthesis."""
    print("Trace:")
    for entry in result.get("trace", []):
        print(f"  - {entry}")
    print(f"Status: {result.get('status')}")
    if result.get("terminal_reason"):
        print(f"Reason: {result['terminal_reason']}")
    print(f"Tokens used (adapter estimate): {result.get('tokens_used')}")
    if result.get("final"):
        print("\nFinal synthesis:")
        print(result["final"])


def exit_code_for(result: dict[str, Any]) -> int:
    """Map a finished run's status to the CLI exit code (see module docs)."""
    status = result.get("status")
    if status == "error":
        print(
            f"Run failed: {result.get('terminal_reason') or 'unknown error'}",
            file=sys.stderr,
        )
        return 2
    if status in LIMIT_STATUSES:
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the demo. Returns a process exit code."""
    args = parse_args(argv)
    settings = resolve_settings(args)
    adapter = build_adapter(settings)
    if isinstance(adapter, OllamaAdapter):
        print(f"Model: {adapter.model} via Ollama at {adapter.base_url}")
    else:
        print("Model: deterministic fake adapter (offline)")
    config: dict[str, Any] = {
        "configurable": {"thread_id": args.thread},
        "recursion_limit": RECURSION_LIMIT,
    }
    try:
        with checkpointer_for(settings, args.db) as saver:
            app = build_graph(
                checkpointer=saver, adapter=adapter, budgets=budgets_from_settings(settings)
            )
            if args.resume:
                result = app.invoke(Command(resume={"approved": not args.reject}), config)
                print_result(result)
                return exit_code_for(result)

            result = app.invoke(initial_state(args.question), config)
            interrupts = result.get("__interrupt__")
            if not interrupts:
                print_result(result)
                return exit_code_for(result)

            payload = interrupts[0].value
            print("Approval gate reached. Payload for the human reviewer:")
            print(json.dumps(payload, indent=2))
            if args.stop_at_approval:
                print("\nRun paused. Resume it with the same --thread plus --resume --approve.")
                return 0

            print("\nAuto-approving for the demo (use --stop-at-approval to pause instead).")
            result = app.invoke(Command(resume={"approved": True}), config)
            print_result(result)
            if isinstance(adapter, OllamaAdapter):
                print(f"Tokens used (reported by Ollama): {adapter.usage_tokens}")
            return exit_code_for(result)
    except ModelOutputError as exc:
        print(f"Run failed: the model produced no valid output. {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
