"""The CI eval gate: fail when eval metrics regress below the baseline.

The gate compares a session's ``summary.json`` against the recorded
thresholds in ``evals/gate_thresholds.json``. The thresholds were
recorded from the Stage 5 fake-adapter session (see
``evals/results/2026-12-24-fake/``); because the fake adapter is
deterministic, exact thresholds are safe — any change that alters
behavior on the golden set moves a metric and trips the gate, which is
the point.

Two modes:

- ``--check <session-dir>`` — compare one session against the
  thresholds; exit 1 with the violations listed when any metric is
  below its floor.
- ``--self-test`` — the full proof, run by ``make eval-gate`` and by
  CI: run the fake session fresh, check it (must pass), then run the
  deliberately regressed analyst variant (citations stripped, see
  :class:`~multiagent_platform.evals.runner.RegressedFakeAdapter`) and
  check that (must fail). The self-test writes a proof log — by default
  to ``evals/results/gate-proof.txt`` — recording both outcomes; the
  proof is a figure in the failure-attribution paper this eval feeds.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from multiagent_platform.evals.runner import DEFAULT_RESULTS, REPO_ROOT, run_session

THRESHOLDS_PATH = REPO_ROOT / "evals" / "gate_thresholds.json"
CHECKED_METRICS = ("success_rate", "citation_resolution_rate")
"""Summary metrics the gate enforces, per system."""


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict[str, Any]:
    """Load the recorded gate thresholds."""
    return json.loads(path.read_text(encoding="utf-8"))


def check_summary(summary: dict[str, Any], thresholds: dict[str, Any]) -> list[str]:
    """Return the list of gate violations in ``summary`` (empty = pass).

    ``summary`` is the per-system summary mapping written by the runner;
    ``thresholds`` maps system -> metric -> floor. A metric recorded as
    ``None`` (e.g. no citations were produced at all) counts as 0.
    """
    violations: list[str] = []
    for system, floors in thresholds.get("systems", {}).items():
        stats = summary.get(system)
        if stats is None:
            violations.append(f"{system}: no runs in session")
            continue
        for metric in CHECKED_METRICS:
            floor = floors.get(metric)
            if floor is None:
                continue
            value = stats.get(metric)
            value = 0.0 if value is None else float(value)
            if value < float(floor):
                violations.append(f"{system}: {metric} {value:.4f} below floor {float(floor):.4f}")
    return violations


def _session_args(out_dir: Path, session_id: str, *, regressed: bool) -> SimpleNamespace:
    return SimpleNamespace(
        tasks=REPO_ROOT / "evals" / "tasks.jsonl",
        out_dir=out_dir,
        session_id=session_id,
        provider="fake",
        model="qwen3-vl:8b-instruct",
        ollama_url="http://localhost:11434",
        host_role="offline (deterministic fake adapter)",
        systems="multi_agent,single_agent",
        task_ids="",
        limit=0,
        regressed_analyst=regressed,
    )


def run_self_test(work_dir: Path, proof_path: Path) -> int:
    """Run the gate proof: normal prompts pass, regressed prompts fail."""
    thresholds = load_thresholds()
    lines = [
        "Eval gate proof",
        f"Date: {date.today().isoformat()}",
        f"Thresholds: {THRESHOLDS_PATH.relative_to(REPO_ROOT)} "
        f"(recorded from session {thresholds.get('recorded_from_session', 'unknown')})",
        "",
    ]
    normal_dir = run_session(_session_args(work_dir / "normal", "gate-normal", regressed=False))
    normal = json.loads((normal_dir / "summary.json").read_text(encoding="utf-8"))["summary"]
    normal_violations = check_summary(normal, thresholds)
    lines.append(f"Normal prompts: gate {'FAIL' if normal_violations else 'PASS'}")
    for violation in normal_violations:
        lines.append(f"  - {violation}")

    regressed_dir = run_session(
        _session_args(work_dir / "regressed", "gate-regressed", regressed=True)
    )
    regressed = json.loads((regressed_dir / "summary.json").read_text(encoding="utf-8"))["summary"]
    regressed_violations = check_summary(regressed, thresholds)
    lines.append(
        f"Regressed analyst (citations stripped): gate {'FAIL' if regressed_violations else 'PASS'}"
    )
    for violation in regressed_violations:
        lines.append(f"  - {violation}")

    ok = not normal_violations and bool(regressed_violations)
    lines += [
        "",
        "Verdict: "
        + (
            "the gate passes on the real prompts and catches the regression."
            if ok
            else "UNEXPECTED — the gate did not behave as required."
        ),
        "",
    ]
    proof_path.parent.mkdir(parents=True, exist_ok=True)
    proof_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Proof written to {proof_path}")
    return 0 if ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the gate CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", type=Path, help="Session directory to check")
    group.add_argument(
        "--self-test",
        action="store_true",
        help="Run the full proof (normal passes, regressed fails)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_RESULTS / "gate-check",
        help="Scratch directory for self-test sessions (not committed)",
    )
    parser.add_argument(
        "--proof",
        type=Path,
        default=DEFAULT_RESULTS / "gate-proof.txt",
        help="Where the self-test writes its proof log",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the gate from the command line."""
    args = parse_args(argv)
    if args.self_test:
        return run_self_test(args.work_dir, args.proof)
    summary = json.loads((args.check / "summary.json").read_text(encoding="utf-8"))["summary"]
    violations = check_summary(summary, load_thresholds())
    if violations:
        print("Eval gate: FAIL")
        for violation in violations:
            print(f"  - {violation}")
        return 1
    print("Eval gate: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
