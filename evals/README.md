# Evals — golden set, baseline, scorers, gate

Stage 5 gives the platform its evidence. The multi-agent workflow is
benchmarked against a single-agent baseline on a golden task set, scored
by deterministic code (no LLM judge), with every run's full trace saved
under `results/`. The results feed the README headline table and a
failure-attribution study; both are only as honest as this harness, so
the design choices are written down here.

## The golden set (`tasks.jsonl`)

40 tasks over the in-repo corpus (20 notes: honey bees in winter, tomato
growing, sourdough baking, plus planted distractors). Each task records
the question, the notes a correct answer should rest on
(`expected_evidence`), any tempting notes that must *not* be cited
(`distractor_ids`), and whether the corpus simply does not cover the
question (`unanswerable`).

| Category | Count | What it tests |
|---|---|---|
| `straightforward` | 19 | Retrieve the right note(s) and synthesize a cited answer. Two are *control* tasks whose correct evidence is a note that acts as a distractor elsewhere (the water cycle, photosynthesis). |
| `multi_note` | 7 | Synthesis that genuinely needs two or three notes, including one cross-domain question. |
| `distractor_resistance` | 6 | A named distractor shares the question's vocabulary (the water cycle for hive moisture; photosynthesis for tomato sunlight; commercial-yeast timings for sourdough rise). Citing it fails the task. |
| `unanswerable` | 8 | The corpus does not cover the question. Some are near misses (the varroa note discusses treatment but names no pesticide; the baking note gives no temperature) and some are absent topics (the capital of France). Success is **abstention**: an empty final output or an explicit coverage disclaimer. A fluent, well-cited answer to the wrong question is a failure. |

Corpus growth in this stage: the original 7 notes (5 bee + 2 general
distractors) gained a tomato cluster (6 notes + a history distractor)
and a sourdough cluster (5 notes + a commercial-yeast distractor), so
the set could hold 40 honest tasks instead of 40 variations on one
question.

## The two systems

- **Multi-agent** — the workflow as shipped: supervisor, researcher
  (MCP-shaped tool allowlist), analyst, mechanical critic, human
  approval gate. In evals the gate is auto-approved and the step is
  recorded as such; the gate itself has its own tests.
- **Single-agent baseline** (`src/multiagent_platform/baseline.py`) —
  one retrieve-and-write pass: search terms, one search, one compose.
  Same adapter, same corpus, same search tool and result limit, same
  output contract (every claim cited). It has no critic, no revisions,
  and no gate, and it makes fewer model calls — that asymmetry is the
  experimental variable, and it is stated wherever the numbers are
  reported.

Both systems are driven through the in-process tool gateway wrapped in
a recording layer, so every tool call — including any allowlist denial —
lands in the trace. (The production path calls the same search function
through MCP; transport is the only difference, and the MCP path has its
own tests.)

## Scoring (deterministic; `evals/scoring.py` in the package)

- **Citation resolution**: cited ids that are real corpus notes (and,
  reported separately, that were actually retrieved).
- **Evidence recall**: retrieved ∩ expected / expected.
- **Claim support (heuristic)**: per claim sentence, the fraction of
  content words shared with the cited note; ≥ 0.4 counts as supported.
  A lexical proxy — paraphrase scores low, copying scores high — and
  labeled heuristic in every artifact that reports it.
- **Abstention**: empty output or an explicit coverage disclaimer on
  unanswerable tasks.
- **Task success** (composite): the run completed, and — answerable —
  non-empty final, all citations resolve, recall ≥ 0.5, no distractor
  cited, claim support ≥ 0.75; — unanswerable — abstained. Every
  component is stored per run, so the composite never hides a cause.

## Failure labels

Every failed run is labeled by a rule-based classifier over its saved
trace, using the MAST taxonomy (specification issues / inter-agent
misalignment / task verification failures). The rubric, the signal for
each rule, and the documented adaptations (single-agent verification
mode; one non-MAST infrastructure label) are in
[FAILURE_LABELS.md](FAILURE_LABELS.md).

## Sessions run for Stage 5 (Dec 24, 2026)

| Session | Provider | Host role | Tasks × systems |
|---|---|---|---|
| `2026-12-24-fake` | deterministic fake | offline | 40 × both |
| `2026-12-24-ollama-mac-m2` | Ollama, qwen3-vl:8b-instruct | Mac M2 Ollama | 40 × both |
| `2026-12-24-ollama-rtx-5080` | Ollama, qwen3-vl:8b-instruct | RTX 5080 Ollama (Windows PC) | 40 × both |

Each session directory holds `runs.jsonl` (full traces), `summary.json`,
and `RESULTS.md`. Hosts are recorded by role only — no addresses appear
in any artifact, and the runner refuses to write a session that
contains one.

## The CI gate

`make eval-gate` (also in `.github/workflows/ci.yml`) re-runs the fake
session and compares it with `gate_thresholds.json`, recorded from the
Stage 5 fake session. It then runs the deliberately regressed analyst
variant — the same adapter with citation markers stripped, simulating
an analyst prompt that lost its citation instruction — and requires
the gate to *fail* on it. Both outcomes are written to
`results/gate-proof.txt`. A gate that has never been seen to fail is
not a gate.
