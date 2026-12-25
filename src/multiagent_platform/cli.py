"""Command-line demo for the workflow.

Runs the full graph end to end against the sample corpus with the
deterministic fake adapter: no API key, no network. By default the CLI
prints the approval payload at the human gate and auto-approves, so the demo
completes in one command. ``--stop-at-approval`` leaves the run paused in the
SQLite checkpoint; a later invocation with ``--resume`` (and ``--approve``
or ``--reject``) on the same ``--db`` and ``--thread`` completes it, even in
a different process.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from langgraph.types import Command

from multiagent_platform.graph import build_graph, sqlite_checkpointer
from multiagent_platform.state import initial_state

DEFAULT_QUESTION = "How do honey bees survive the winter?"
DEFAULT_DB = Path(".checkpoints/demo.sqlite")
RECURSION_LIMIT = 25


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite checkpoint file")
    parser.add_argument("--thread", default="demo", help="Checkpoint thread id")
    parser.add_argument(
        "--stop-at-approval",
        action="store_true",
        help="Leave the run paused at the human approval gate",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume a paused run on the same --db/--thread"
    )
    decision = parser.add_mutually_exclusive_group()
    decision.add_argument("--approve", action="store_true", help="Approve when resuming")
    decision.add_argument("--reject", action="store_true", help="Reject when resuming")
    return parser.parse_args(argv)


def print_result(result: dict[str, Any]) -> None:
    """Print the node-visit trace and the final synthesis."""
    print("Trace:")
    for entry in result.get("trace", []):
        print(f"  - {entry}")
    print(f"Status: {result.get('status')}")
    print(f"Tokens used (adapter estimate): {result.get('tokens_used')}")
    if result.get("final"):
        print("\nFinal synthesis:")
        print(result["final"])


def main(argv: list[str] | None = None) -> int:
    """Run the demo. Returns a process exit code."""
    args = parse_args(argv)
    config: dict[str, Any] = {
        "configurable": {"thread_id": args.thread},
        "recursion_limit": RECURSION_LIMIT,
    }
    with sqlite_checkpointer(args.db) as saver:
        app = build_graph(checkpointer=saver)
        if args.resume:
            result = app.invoke(Command(resume={"approved": not args.reject}), config)
            print_result(result)
            return 0

        result = app.invoke(initial_state(args.question), config)
        interrupts = result.get("__interrupt__")
        if not interrupts:
            print_result(result)
            return 0

        payload = interrupts[0].value
        print("Approval gate reached. Payload for the human reviewer:")
        print(json.dumps(payload, indent=2))
        if args.stop_at_approval:
            print(
                "\nRun paused. Resume it with:\n"
                f"  map-demo --db {args.db} --thread {args.thread} --resume --approve"
            )
            return 0

        print("\nAuto-approving for the demo (use --stop-at-approval to pause instead).")
        result = app.invoke(Command(resume={"approved": True}), config)
        print_result(result)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
