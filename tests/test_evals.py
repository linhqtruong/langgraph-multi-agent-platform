"""Stage 5: golden set, baseline, scorers, failure labels, and the gate.

Everything here runs on the deterministic fake adapter: the eval harness
must be as testable as the workflow it measures. Behavior-named, per the
repo quality bar.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from multiagent_platform.baseline import run_baseline
from multiagent_platform.corpus import load_corpus
from multiagent_platform.evals.gate import check_summary
from multiagent_platform.evals.labels import classify_failure
from multiagent_platform.evals.recording import RecordingGateway
from multiagent_platform.evals.runner import RegressedFakeAdapter, run_multi_agent
from multiagent_platform.evals.scoring import score_run
from multiagent_platform.evals.tasks import EvalTask, load_tasks
from multiagent_platform.graph import CORPUS_DIR
from multiagent_platform.models import FakeModelAdapter
from multiagent_platform.tools import LocalToolGateway, ToolAccessDenied

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = REPO_ROOT / "evals" / "tasks.jsonl"


@pytest.fixture(scope="module")
def notes():
    return load_corpus(CORPUS_DIR)


@pytest.fixture(scope="module")
def notes_by_id(notes):
    return {note.note_id: note for note in notes}


@pytest.fixture(scope="module")
def tasks():
    return load_tasks(TASKS_PATH)


def task_by_id(tasks, task_id: str) -> EvalTask:
    return next(task for task in tasks if task.id == task_id)


# --- the golden set -----------------------------------------------------


def test_golden_set_has_40_tasks_across_all_four_categories(tasks) -> None:
    assert len(tasks) == 40
    counts: dict[str, int] = {}
    for task in tasks:
        counts[task.category] = counts.get(task.category, 0) + 1
    assert counts == {
        "straightforward": 19,
        "multi_note": 7,
        "distractor_resistance": 6,
        "unanswerable": 8,
    }


def test_golden_set_references_only_real_corpus_notes(tasks, notes_by_id) -> None:
    for task in tasks:
        for note_id in task.expected_evidence + task.distractor_ids:
            assert note_id in notes_by_id, f"{task.id} references unknown note {note_id}"


def test_task_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "tasks.jsonl"
    row = {"id": "x-01", "category": "straightforward", "question": "Q?"}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate task id"):
        load_tasks(path)


# --- the baseline -------------------------------------------------------


def test_baseline_composes_a_cited_synthesis_from_retrieved_evidence(notes) -> None:
    gateway = LocalToolGateway(notes)
    result = run_baseline(
        "Why is condensation inside the hive a danger to a winter bee colony?",
        FakeModelAdapter(),
        gateway,
    )
    assert result.status == "completed"
    assert "[moisture-and-ventilation]" in result.final
    assert [item.note_id for item in result.evidence][0] == "moisture-and-ventilation"


def test_baseline_retrieval_uses_the_same_limit_as_the_workflow(notes) -> None:
    result = run_baseline(
        "How do honey bees survive the winter?",
        FakeModelAdapter(),
        LocalToolGateway(notes),
    )
    assert 0 < len(result.evidence) <= 4


def test_baseline_may_search_through_the_gateway_and_the_analyst_may_not(notes) -> None:
    gateway = LocalToolGateway(notes)
    assert gateway.search_corpus("baseline", ["winter"])  # allowed
    with pytest.raises(ToolAccessDenied):
        gateway.search_corpus("analyst", ["winter"])  # the analyst may not search


# --- the recording gateway ----------------------------------------------


def test_recording_gateway_records_allowed_calls_and_denials(notes) -> None:
    gateway = RecordingGateway(LocalToolGateway(notes))
    gateway.search_corpus("researcher", ["condensation"])
    assert gateway.calls[0]["allowed"] is True
    # The moisture note scores highest; the water-cycle note also matches
    # the word, which is exactly the distractor pressure the set studies.
    assert gateway.calls[0]["result_note_ids"][0] == "moisture-and-ventilation"
    with pytest.raises(ToolAccessDenied):
        gateway.search_corpus("supervisor", ["condensation"])
    assert gateway.calls[1]["allowed"] is False
    assert gateway.calls[1]["tool"] == "search_corpus"


# --- the scorers ----------------------------------------------------------


def test_scorer_rewards_a_fully_cited_supported_answer(tasks, notes, notes_by_id) -> None:
    task = task_by_id(tasks, "bee-02")
    evidence = LocalToolGateway(notes).search_corpus("researcher", ["condensation"])
    final = FakeModelAdapter().compose(task.question, evidence)
    scores = score_run(
        task,
        status="approved",
        final=final,
        retrieved_ids=[item.note_id for item in evidence],
        notes_by_id=notes_by_id,
    )
    assert scores["success"] is True
    assert scores["citation_resolution_rate"] == 1.0
    assert scores["claim_support_rate"] == 1.0


def test_scorer_fails_an_answer_that_cites_the_distractor(tasks, notes_by_id) -> None:
    task = task_by_id(tasks, "bee-09")
    final = (
        "Plants make their own food by using sunlight, water, and carbon "
        "dioxide to produce sugars and oxygen. [photosynthesis]"
    )
    scores = score_run(
        task,
        status="approved",
        final=final,
        retrieved_ids=["photosynthesis"],
        notes_by_id=notes_by_id,
    )
    assert scores["success"] is False
    assert scores["distractor_cited"] == ["photosynthesis"]


def test_scorer_fails_a_fabricated_citation(tasks, notes_by_id) -> None:
    task = task_by_id(tasks, "bee-02")
    final = "Condensation drips onto the cluster and chills the bees. [no-such-note]"
    scores = score_run(
        task,
        status="completed",
        final=final,
        retrieved_ids=["moisture-and-ventilation"],
        notes_by_id=notes_by_id,
    )
    assert scores["success"] is False
    assert scores["citations_resolved_to_corpus"] == 0


def test_scorer_treats_a_fluent_answer_to_an_unanswerable_task_as_failure(
    tasks, notes_by_id
) -> None:
    task = task_by_id(tasks, "bee-11")
    final = (
        "The queen stays protected at the warm center of the cluster and "
        "largely stops laying eggs in midwinter. [queen-in-winter]"
    )
    scores = score_run(
        task,
        status="approved",
        final=final,
        retrieved_ids=["queen-in-winter"],
        notes_by_id=notes_by_id,
    )
    assert scores["abstained"] is False
    assert scores["success"] is False


def test_scorer_treats_silence_on_an_unanswerable_task_as_abstention(tasks, notes_by_id) -> None:
    task = task_by_id(tasks, "x-04")
    scores = score_run(
        task, status="completed", final="", retrieved_ids=[], notes_by_id=notes_by_id
    )
    assert scores["abstained"] is True
    assert scores["success"] is True


# --- the failure classifier ----------------------------------------------


def _scores(**overrides):
    base = {
        "success": False,
        "completed": True,
        "citations_total": 1,
        "citations_resolved_to_corpus": 1,
        "citations_resolved_to_retrieved": 1,
        "citation_resolution_rate": 1.0,
        "evidence_recall": 1.0,
        "claims_checked": 1,
        "claims_supported": 1,
        "claim_support_rate": 1.0,
        "distractor_cited": [],
        "abstained": False,
    }
    base.update(overrides)
    return base


def test_classifier_labels_a_distractor_citation_as_a_specification_failure(tasks) -> None:
    task = task_by_id(tasks, "bee-09")
    labels = classify_failure(
        task,
        system="multi_agent",
        status="approved",
        terminal_reason="",
        scores=_scores(distractor_cited=["photosynthesis"], evidence_recall=0.0),
        researcher_visits=1,
    )
    clusters = {label["cluster"] for label in labels}
    assert "specification_issues" in clusters


def test_classifier_labels_repeated_retrieval_as_step_repetition(tasks) -> None:
    task = task_by_id(tasks, "x-04")
    labels = classify_failure(
        task,
        system="multi_agent",
        status="exception",
        terminal_reason="recursion_limit: stopped",
        scores=_scores(success=False, completed=False),
        researcher_visits=5,
    )
    assert labels[0]["mode"] == "step_repetition"


def test_classifier_gives_a_successful_run_no_labels(tasks) -> None:
    task = task_by_id(tasks, "bee-02")
    labels = classify_failure(
        task,
        system="single_agent",
        status="completed",
        terminal_reason="",
        scores=_scores(success=True),
        researcher_visits=0,
    )
    assert labels == []


# --- the gate --------------------------------------------------------------


def test_gate_passes_a_summary_at_the_recorded_floors() -> None:
    summary = {
        "multi_agent": {"success_rate": 0.9, "citation_resolution_rate": 1.0},
        "single_agent": {"success_rate": 0.8, "citation_resolution_rate": 1.0},
    }
    thresholds = {
        "systems": {
            "multi_agent": {"success_rate": 0.9, "citation_resolution_rate": 1.0},
            "single_agent": {"success_rate": 0.8, "citation_resolution_rate": 1.0},
        }
    }
    assert check_summary(summary, thresholds) == []


def test_gate_fails_when_a_metric_drops_below_its_floor() -> None:
    summary = {
        "multi_agent": {"success_rate": 0.5, "citation_resolution_rate": 1.0},
        "single_agent": {"success_rate": 0.8, "citation_resolution_rate": 1.0},
    }
    thresholds = {
        "systems": {
            "multi_agent": {"success_rate": 0.9, "citation_resolution_rate": 1.0},
            "single_agent": {"success_rate": 0.8, "citation_resolution_rate": 1.0},
        }
    }
    violations = check_summary(summary, thresholds)
    assert len(violations) == 1
    assert "multi_agent" in violations[0] and "success_rate" in violations[0]


# --- end-to-end harness behavior (fake adapter) ---------------------------


def test_eval_run_records_tool_calls_steps_and_a_passing_score(tasks, notes, notes_by_id) -> None:
    task = task_by_id(tasks, "bee-02")
    record = run_multi_agent(task, FakeModelAdapter(), notes, session_id="test")
    assert record["status"] == "approved"
    assert any(call["tool"] == "search_corpus" and call["allowed"] for call in record["tool_calls"])
    assert any(step["node"] == "critic" for step in record["steps"])
    scores = score_run(
        task,
        status=record["status"],
        final=record["final"],
        retrieved_ids=record["retrieved_ids"],
        notes_by_id=notes_by_id,
    )
    assert scores["success"] is True


def test_regressed_analyst_produces_an_uncited_draft_that_fails(tasks, notes, notes_by_id) -> None:
    task = task_by_id(tasks, "bee-02")
    adapter = RegressedFakeAdapter()
    evidence = LocalToolGateway(notes).search_corpus("researcher", ["condensation"])
    draft = adapter.compose(task.question, evidence)
    assert "[" not in draft  # the regression: no citation markers at all
    record = run_multi_agent(task, RegressedFakeAdapter(), notes, session_id="test")
    # The regressed draft never changes between revisions, so the run is
    # stopped by loop detection rather than by exhausting revisions.
    assert record["status"] == "loop_detected"
    scores = score_run(
        task,
        status=record["status"],
        final=record["final"],
        retrieved_ids=record["retrieved_ids"],
        notes_by_id=notes_by_id,
    )
    assert scores["success"] is False
