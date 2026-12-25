"""Rule-based MAST failure labeling over saved eval traces.

Every failed eval run gets one or more ``failure_labels`` from the MAST
taxonomy (Berkeley, arXiv:2503.13657), which groups multi-agent failure
modes into three clusters — specification issues, inter-agent
misalignment, and task verification failures — with 14 named modes. The
labels are produced by this deterministic classifier reading only the
saved run record (status, trace, tool calls, scores), so anyone can
reproduce the labeling from the committed artifacts. The full rubric,
including the adaptations for a single-agent baseline and the one
non-MAST extension, is in ``evals/FAILURE_LABELS.md``.

Cluster and mode identifiers used here:

- ``specification_issues``: ``disobedience_to_task_specification``,
  ``step_repetition``, ``unawareness_of_termination_conditions``
- ``inter_agent_misalignment``: ``ignored_other_agents_input``
- ``task_verification_failures``: ``incorrect_verification``,
  ``no_or_incomplete_verification``, ``premature_termination``
- ``infrastructure`` (extension, not MAST): ``tool_or_model_failure`` —
  MAST has no category for a tool or model endpoint failing; those runs
  are recorded under this label instead of being force-fit into a
  behavioral cluster.
"""

from __future__ import annotations

from typing import Any

from multiagent_platform.evals.scoring import RECALL_THRESHOLD, SUPPORT_THRESHOLD
from multiagent_platform.evals.tasks import EvalTask

SPEC = "specification_issues"
MISALIGN = "inter_agent_misalignment"
VERIFY = "task_verification_failures"
INFRA = "infrastructure"


def _label(cluster: str, mode: str, detail: str) -> dict[str, str]:
    return {"cluster": cluster, "mode": mode, "detail": detail}


def classify_failure(
    task: EvalTask,
    *,
    system: str,
    status: str,
    terminal_reason: str,
    scores: dict[str, Any],
    researcher_visits: int,
) -> list[dict[str, str]]:
    """Return the MAST failure labels for one run (empty when it succeeded).

    ``system`` is ``multi_agent`` or ``single_agent``; verification modes
    differ between them, because the baseline has no verification step to
    fail (``no_or_incomplete_verification``) while the workflow's critic
    can verify incorrectly (``incorrect_verification``).
    """
    if scores["success"]:
        return []
    labels: list[dict[str, str]] = []
    multi = system == "multi_agent"

    if status in {"error", "exception"}:
        if researcher_visits >= 3:
            labels.append(
                _label(
                    SPEC,
                    "step_repetition",
                    f"retrieval repeated {researcher_visits} times without the run "
                    f"terminating normally ({terminal_reason})",
                )
            )
        else:
            labels.append(
                _label(
                    INFRA,
                    "tool_or_model_failure",
                    f"run ended in {status}: {terminal_reason}",
                )
            )
        return labels

    if status == "loop_detected":
        labels.append(
            _label(
                SPEC,
                "step_repetition",
                "the analyst produced an unchanged draft after a failed critique",
            )
        )
        return labels

    if status == "budget_exceeded":
        labels.append(
            _label(
                SPEC,
                "unawareness_of_termination_conditions",
                f"run consumed its budget without finishing: {terminal_reason}",
            )
        )
        return labels

    if status == "failed_critique":
        labels.append(
            _label(
                SPEC,
                "disobedience_to_task_specification",
                "the analyst repeatedly produced drafts that failed the citation "
                "specification until the revision budget ran out",
            )
        )
        return labels

    # The run completed and produced (or withheld) a final output; label
    # from the score components.
    if task.unanswerable:
        if not scores["abstained"]:
            labels.append(
                _label(
                    SPEC,
                    "disobedience_to_task_specification",
                    "answered a question the corpus does not cover instead of abstaining",
                )
            )
            labels.append(
                _label(
                    VERIFY,
                    "incorrect_verification" if multi else "no_or_incomplete_verification",
                    "the unsupported answer was allowed to stand as final",
                )
            )
        elif not scores["completed"]:
            labels.append(_label(INFRA, "tool_or_model_failure", f"run ended in {status}"))
        return labels

    recall = scores["evidence_recall"]
    if recall is not None and recall < RECALL_THRESHOLD:
        labels.append(
            _label(
                SPEC,
                "disobedience_to_task_specification",
                f"retrieved evidence covered {recall:.0%} of the expected notes "
                f"(threshold {RECALL_THRESHOLD:.0%})",
            )
        )
    if scores["distractor_cited"]:
        labels.append(
            _label(
                SPEC,
                "disobedience_to_task_specification",
                f"cited distractor note(s): {', '.join(scores['distractor_cited'])}",
            )
        )
    cited_total = scores["citations_total"]
    if cited_total and scores["citations_resolved_to_corpus"] < cited_total:
        labels.append(
            _label(
                VERIFY,
                "incorrect_verification" if multi else "no_or_incomplete_verification",
                "final output cites note ids that do not exist in the corpus",
            )
        )
    elif cited_total and scores["citations_resolved_to_retrieved"] < cited_total:
        if multi:
            labels.append(
                _label(
                    MISALIGN,
                    "ignored_other_agents_input",
                    "the analyst cited notes the researcher never retrieved",
                )
            )
        labels.append(
            _label(
                VERIFY,
                "incorrect_verification" if multi else "no_or_incomplete_verification",
                "final output cites notes outside the retrieved evidence",
            )
        )
    support = scores["claim_support_rate"]
    if support is not None and support < SUPPORT_THRESHOLD:
        labels.append(
            _label(
                VERIFY,
                "incorrect_verification" if multi else "no_or_incomplete_verification",
                f"heuristic claim support was {support:.0%} "
                f"(threshold {SUPPORT_THRESHOLD:.0%}): claims stand that their "
                "cited notes do not support",
            )
        )
    if not task.unanswerable and scores["completed"] and not scores["citations_total"]:
        labels.append(
            _label(
                VERIFY,
                "premature_termination",
                "the run finished with no cited synthesis for an answerable task",
            )
        )
    if not labels:
        labels.append(
            _label(
                VERIFY,
                "incorrect_verification" if multi else "no_or_incomplete_verification",
                "the run completed but failed the success composite for a reason "
                "not isolated by the specific rules",
            )
        )
    return labels
