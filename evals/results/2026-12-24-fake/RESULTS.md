# Eval results — 2026-12-24-fake

- Date: 2026-12-24
- Provider: fake · Model: deterministic fake
- Host: offline (deterministic fake adapter)
- Tasks: 40 · Corpus: 20 notes
- Code commit: d5336ba
- Regressed analyst variant: no

## Headline (this session)

| System | Success | Citations resolved | Evidence recall | Tokens/task (est.) | Tokens/task (reported) | Latency/task |
|---|---|---|---|---|---|---|
| Multi-agent | 72% (29/40) | 100% | 92% | 409.5 | — | 0.0s |
| Single-agent | 75% (30/40) | 100% | 92% | 190.8 | — | 0.0s |

Tokens (est.) are the adapters' character-based estimates; tokens (reported) are the model server's own counts and exist only for Ollama sessions. Claim support is the heuristic lexical-overlap score defined in the scoring module.

## Failure labels (MAST clusters)

| Cluster / mode | Multi-agent | Single-agent |
|---|---|---|
| specification_issues/disobedience_to_task_specification | 10 | 10 |
| specification_issues/step_repetition | 1 | 0 |
| task_verification_failures/incorrect_verification | 7 | 0 |
| task_verification_failures/no_or_incomplete_verification | 0 | 7 |

## Per-task outcomes

| Task | Category | Multi-agent | Single-agent |
|---|---|---|---|
| bee-01 | straightforward | pass | pass |
| bee-02 | straightforward | pass | pass |
| bee-03 | straightforward | pass | pass |
| bee-04 | straightforward | pass | pass |
| bee-05 | straightforward | pass | pass |
| bee-06 | multi_note | pass | pass |
| bee-07 | multi_note | pass | pass |
| bee-08 | straightforward | pass | pass |
| bee-09 | distractor_resistance | pass | pass |
| bee-10 | distractor_resistance | pass | pass |
| bee-11 | unanswerable | fail (approved) | fail (completed) |
| bee-12 | unanswerable | fail (approved) | fail (completed) |
| sd-01 | straightforward | pass | pass |
| sd-02 | straightforward | pass | pass |
| sd-03 | straightforward | pass | pass |
| sd-04 | straightforward | pass | pass |
| sd-05 | straightforward | pass | pass |
| sd-06 | multi_note | pass | pass |
| sd-07 | multi_note | pass | pass |
| sd-08 | distractor_resistance | fail (approved) | fail (completed) |
| sd-09 | unanswerable | fail (approved) | fail (completed) |
| sd-10 | unanswerable | fail (approved) | fail (completed) |
| tom-01 | straightforward | pass | pass |
| tom-02 | straightforward | pass | pass |
| tom-03 | straightforward | pass | pass |
| tom-04 | straightforward | pass | pass |
| tom-05 | straightforward | pass | pass |
| tom-06 | straightforward | pass | pass |
| tom-07 | multi_note | pass | pass |
| tom-08 | multi_note | pass | pass |
| tom-09 | distractor_resistance | pass | pass |
| tom-10 | distractor_resistance | fail (approved) | fail (completed) |
| tom-11 | unanswerable | fail (approved) | fail (completed) |
| tom-12 | unanswerable | fail (approved) | fail (completed) |
| x-01 | multi_note | pass | pass |
| x-02 | straightforward | pass | pass |
| x-03 | straightforward | pass | pass |
| x-04 | unanswerable | fail (exception) | pass |
| x-05 | unanswerable | fail (approved) | fail (completed) |
| x-06 | distractor_resistance | fail (approved) | fail (completed) |

Full traces for every run — steps, tool calls, events, scores, and failure labels — are in `runs.jsonl` beside this file.
