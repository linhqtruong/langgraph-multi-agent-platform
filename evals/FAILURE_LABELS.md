# Failure labels — the MAST rubric used by the eval classifier

Every failed eval run carries `failure_labels`, produced by the
deterministic classifier in `src/multiagent_platform/evals/labels.py`
from the saved run record alone. Anyone can re-run the classifier over
`evals/results/*/runs.jsonl` and reproduce the labels exactly; nothing
is labeled by hand after the fact.

The taxonomy is **MAST** (Cemri et al., *Why Do Multi-Agent LLM Systems
Fail?*, arXiv:2503.13657): three clusters, 14 modes. This study uses
the subset of modes its signals can actually distinguish, listed below.
Modes the harness cannot observe (for example, loss of conversation
history in a system with durable checkpoints) are not guessed at.

## Clusters and modes used

### `specification_issues` (MAST cluster 1)

| Mode | Classifier signal |
|---|---|
| `disobedience_to_task_specification` (1.1) | The run answered an unanswerable question instead of abstaining; cited a named distractor; retrieved less than half the expected evidence; or (multi-agent) ended `failed_critique` — the analyst repeatedly produced drafts violating the citation specification. |
| `step_repetition` (1.3) | Status `loop_detected` (unchanged draft after a failed critique), or a run that died on the recursion limit after ≥ 3 researcher visits — retrieval looping with no progress and no termination. |
| `unawareness_of_termination_conditions` (1.5) | Status `budget_exceeded`: the run consumed a resource budget (tokens, steps, wall-clock) without finishing. *Adaptation:* MAST's mode concerns termination conditions generally; this study counts the run's explicit budgets among them. |

### `inter_agent_misalignment` (MAST cluster 2)

| Mode | Classifier signal |
|---|---|
| `ignored_other_agents_input` (2.5) | Multi-agent only: the final output cites notes the researcher never retrieved — the analyst worked outside the evidence it was handed. (The baseline has no other agent to ignore, so this label cannot apply to it.) |

### `task_verification_failures` (MAST cluster 3)

| Mode | Classifier signal |
|---|---|
| `incorrect_verification` (3.3) | Multi-agent: the critic passed a final output that the scorers show is defective — fabricated or unretrieved citations, heuristic claim support below threshold, or an answer to an unanswerable question allowed to stand. |
| `no_or_incomplete_verification` (3.2) | Single-agent: the same defects as above. *Adaptation:* the baseline has no verification step at all, so its defective outputs are verification failures of absence rather than of commission. |
| `premature_termination` (3.1) | The run completed with no cited synthesis for an answerable task (for example, the baseline composing over an empty retrieval). |

### `infrastructure` (extension — not MAST)

| Mode | Classifier signal |
|---|---|
| `tool_or_model_failure` | Status `error`/`exception` not explained by step repetition: a tool call failed after retries, or the model never produced schema-valid output. MAST is a taxonomy of agent *behavior*; it has no category for an endpoint being down. Rather than force-fit such runs into a behavioral cluster, this study records them under this explicit extension label, and the headline tables report it as its own row. |

## Rules of application

- A run may carry several labels when several independent defects are
  present (an unanswerable question answered from a distractor gets
  both specification labels that apply, plus the verification label).
- Terminal reliability statuses (`error`, `loop_detected`,
  `budget_exceeded`, `failed_critique`) short-circuit the score-based
  rules: the status already names the failure, and the classifier
  records exactly that.
- Successful runs carry no labels.
- If a completed run fails the success composite for a reason no
  specific rule isolates, the classifier falls back to the system's
  verification mode with a detail saying so — a visible admission, not
  a silent bucket.
