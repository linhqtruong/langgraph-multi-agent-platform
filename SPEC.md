# SPEC — Multi-Agent Platform, Hardened — v1

Date: Dec 24, 2026. Derived from PLAN.md + TEARDOWN.md. This is the contract for
Stages 1–6; changes to this spec are made here first, then in code.

## 1. Purpose

One hardened multi-agent workflow — **Research → Critique → Cited Synthesis** — built
on LangGraph (Python 1.3.x), proving production concerns that framework examples
skip: durable checkpointing with restart-resume, a human approval interrupt, enforced
budgets, mechanically verified citations, and (Stage 5) an eval with a single-agent
baseline. Clean-room implementation; no AIMNOW product code.

## 2. Workflow (v1)

1. **Supervisor** creates the plan and routes. Routing is deterministic code over
   typed state (not an LLM's free choice) in v1.
2. **Researcher** retrieves evidence from the corpus via its tool allowlist.
3. **Analyst** drafts a synthesis in which every claim sentence carries a citation
   to a retrieved evidence note.
4. **Critic** mechanically verifies the draft: every claim sentence has a citation,
   every citation resolves to retrieved evidence. On failure it sends the draft back
   to the Analyst (bounded revisions).
5. **Approval (HITL interrupt)** pauses the run durably. A human approves or rejects.
   Only an approved draft becomes `final`. Nothing is "published" without approval.

Sample question for the demo: *"How do honey bees survive the winter?"* against the
in-repo sample corpus (Stage 1). Linh's real databases are out of scope until a
later stage (see §9).

## 3. Typed state schema

LangGraph `TypedDict` state; all values JSON-native so checkpoints serialize cleanly.
Structured payloads are validated through Pydantic models at every node boundary
before entering state (see §8 quality bar).

| Field | Type | Reducer | Meaning |
|---|---|---|---|
| `question` | `str` | overwrite | The user's research question |
| `plan` | `list[str]` | overwrite | Supervisor's step list |
| `evidence` | `list[dict]` | merge by `note_id` (dedupe) | Retrieved notes, as validated `Evidence` model dumps |
| `draft` | `str` | overwrite | Analyst's cited synthesis draft |
| `citations` | `list[str]` | overwrite | Note ids cited in the current draft |
| `critique` | `dict \| None` | overwrite | Validated `Critique` model dump; `None` until the critic runs |
| `revision_count` | `int` | overwrite | Analyst revisions after a failed critique |
| `status` | `str` | overwrite | `running` → `awaiting_approval` → `approved` \| `rejected` |
| `final` | `str` | overwrite | The approved synthesis; empty until approval |
| `trace` | `list[str]` | append | Node-visit trace, in order |
| `tokens_used` | `int` | add | Adapter-reported token estimate, accumulated per node |
| `steps_used` | `int` | add | Supervisor visits, accumulated (Stage 4 budget checks) |
| `started_at` | `float` | overwrite | Run start (epoch seconds), set at the first supervisor visit |
| `draft_hash` | `str` | overwrite | SHA-256 of the current draft (Stage 4 loop detection) |
| `unchanged_drafts` | `int` | overwrite | Consecutive drafts identical to their predecessor |
| `terminal_reason` | `str` | overwrite | Why the run stopped, for non-approval terminal statuses |
| `events` | `list[dict]` | append | Structured event log (budget / retry / loop / error events), persisted with the checkpoint for later analysis |

Pydantic boundary models: `Evidence` (note_id, title, claim, excerpt, score),
`Critique` (passed, issues, checked_claims). Hand-offs that fail validation raise —
they never enter state silently.

## 4. Agents, roles, tool allowlists

Tools are called through a gateway that enforces the allowlist before any
tool runs. Since Stage 2 the default gateway calls the tools through the
in-repo MCP server (stdio transport, official Python SDK); a local gateway
that calls the same functions in-process exists for unit tests and custom
in-memory corpora. Allowlists are enforced in code: a node can only call
the tools listed for it, and a test proves a denied call is refused.

| Node | Role | Allowed tools | Model use |
|---|---|---|---|
| `supervisor` | Plan + route | none | Adapter `plan()` only |
| `researcher` | Retrieve evidence | `search_corpus`, `read_note` | Adapter `search_terms()` |
| `analyst` | Draft cited synthesis | none (works from state evidence) | Adapter `compose()` |
| `critic` | Verify citations mechanically | `read_note` (spot-check) | none — deterministic checks |
| `approval` | HITL gate | none | none — `interrupt()` |

## 5. Checkpointing design

- Stage 1: `SqliteSaver` (langgraph-checkpoint-sqlite) on a local file; the demo and
  tests use it so pause/resume survives process restarts.
- Stage 2+: PostgresSaver via docker-compose for the production-shaped
  path — verified Dec 24, 2026 against the compose Postgres on the dev
  machine (pause → new graph instance → resume → approved), including a
  two-process CLI run. SQLite remains the default. The compose service
  uses trust auth on localhost so the repo stores no password; real
  deployments pass their own `POSTGRES_DSN`. InMemorySaver is used only
  inside unit tests that do not test persistence.
- Every run carries a `thread_id`; state is checkpointed at every super-step.
- The checkpoint-resume test (Stage 1) proves: run → interrupt at approval → discard
  graph → new graph instance on the same SQLite file → resume → completes.

## 6. HITL interrupt design

- The `approval` node calls `langgraph.types.interrupt()` with a JSON payload:
  `{question, draft, citations, critique}`.
- Resume with `Command(resume={"approved": true|false})`.
- Approval node is side-effect free before the interrupt call (LangGraph re-runs the
  node from its start on resume).
- CLI behavior: by default the CLI prints the approval payload and auto-approves so
  the demo runs in one command; `--stop-at-approval` leaves the run paused, and a
  second invocation with `--resume --approve|--reject` on the same `--db`/`--thread`
  completes it — across processes, against the same checkpoint file.
- Stage 3 (built Dec 24, 2026) replaced the CLI gate with a React/TS
  approval UI; the graph contract (payload + resume shape) did not change.
  A FastAPI service (`api.py`) wraps the graph: `POST /api/runs` starts a
  run on a background thread against a per-run SQLite checkpoint,
  `GET /api/runs/{id}` returns the state snapshot, `GET /api/runs/{id}/events`
  streams node/status events as Server-Sent Events, and
  `POST /api/runs/{id}/decision` resumes the graph with
  `Command(resume={"approved": bool})`. SSE was chosen over WebSocket
  because the event flow is one-way (server -> client) and decisions are
  ordinary POSTs; the API never edits graph state directly. The UI
  (React 19 + TypeScript + Vite, in `web/`) shows the live pipeline, the
  approval screen (draft with citation chips, evidence, critic verdict),
  and the approved/rejected result states; `?run=<id>` deep-links to an
  existing run. The API is unauthenticated and localhost-only — a known
  v1 limitation, stated in the README.

## 7. Budgets, retries, loop rules

Implemented in `reliability.py` (Stage 4) and wired into the nodes:

- **Budgets.** Every run carries a `Budgets` value — `max_tokens` (20,000),
  `max_steps` (50), `max_seconds` (600), `max_revisions` (2; the former
  `MAX_REVISIONS` constant is now the default) — configured via the
  `BUDGET_*` environment variables, CLI flags, per-run API fields, or the
  `build_graph(budgets=...)` argument. The supervisor checks them at every
  visit; a violation ends the run with `status = "budget_exceeded"`, a
  `terminal_reason` naming the budget (e.g. `budget_exceeded: tokens
  (limit 10, used 195)`), and nothing published. The checkpoint remains
  fully inspectable. The wall-clock check happens at supervisor visits,
  not by preempting a node mid-flight.
- **Revision budget.** Critic failures send the draft back at most
  `max_revisions` times; a further failure ends the run with
  `status = "failed_critique"` and the issues recorded.
- **Loop detection.** The analyst hashes every draft. If a draft is
  byte-identical to its predecessor after a failed critique, the run is
  making no progress and the critic ends it with
  `status = "loop_detected"` — before the revision budget is exhausted.
  Longer cycles are bounded by the step budget and the graph
  `recursion_limit` (set explicitly, 25, on every invoke).
- **Retries.** One shared policy (`RetryPolicy`: 3 attempts, exponential
  backoff 0.5s → 1s → 2s capped at 8s) retries *transient* failures only —
  timeouts, transport errors, HTTP 5xx, and the tool layer's
  `TransientToolError`/`ToolTimeoutError`. Deterministic failures (schema
  validation, allowlist denials, HTTP 4xx) are never retried. The policy
  covers MCP tool calls (researcher) and the Ollama adapter's HTTP calls;
  retry attempts are recorded in the trace and in the structured `events`
  log. Exhausted tool failures and persistent model-output failures end
  the run with `status = "error"` and a `terminal_reason` prefixed
  `tool_error:` / `model_output:`; the CLI maps that status to exit code
  2 and `budget_exceeded`/`loop_detected`/`failed_critique` to exit
  code 3. Model-output handling itself landed in Stage 2 (a divergence
  from the original staging, required by the Stage 2 brief): the Ollama
  adapter validates every response against Pydantic schemas and retries
  malformed output a bounded number of times (3), then raises
  `ModelOutputError`.
- **Failure-recovery suite.** `tests/test_reliability.py` injects each
  failure mode with stubs (tool error, tool timeout, transient recovery,
  allowlist denial, persistent malformed output, stuck loop, each budget,
  unreachable endpoint at graph and CLI level) and asserts the terminal
  status plus an empty `final` — never merely an exception type.

## 8. World-class quality bar

This repo is a public portfolio artifact. Quality is a feature, and these rules bind
every stage:

**Code**
- Type-annotated Python throughout; no untyped public functions.
- Pydantic models for all structured data crossing node boundaries; schema
  validation on every agent hand-off (see §3).
- Ruff (lint + format) configured in `pyproject.toml`; committed code passes
  `ruff check` and `ruff format --check` clean.
- Small, focused modules; no god-files; meaningful names; docstrings on public
  modules, classes, and functions; no dead code; **no TODOs in committed code** —
  future work lives in this SPEC's roadmap, not in comments.
- Tests are named for behavior (`test_..._does_...`) and every stage's acceptance
  tests must pass before the stage is called done.

**README**
- The README is the product's landing page: pitch, why-it-exists, architecture
  diagram, production-concern feature list, a quickstart verified to work as
  written, real demo output (pasted from an actual run, never fabricated),
  layout tree, design decisions, roadmap, honest limitations.
- Every claim in the README must be true of the code as committed at that stage;
  future work is labeled roadmap, never presented as a feature. No inflated
  numbers, no fake badges, no badge walls, no emoji spam.

**Process**
- `make setup / make test / make lint / make demo` are the canonical entry points.
- Each stage ends with: tests green, ruff clean, README claims re-checked against
  the code, and a git commit that says what the stage actually delivered.

## 9. Evals (Stage 5 — built Dec 24, 2026)

As built (the plan above, with the deltas this stage actually made):

- **Golden set:** 40 tasks in `evals/tasks.jsonl` over the corpus, which
  grew from 7 to 20 notes for this stage (tomato-growing and sourdough
  clusters added, each with planted distractors). Mix: 19
  straightforward, 7 multi-note, 6 distractor-resistance, 8
  unanswerable. Each task carries expected evidence ids (or
  `unanswerable: true`) and scoring notes. Design: `evals/README.md`.
- **Systems compared:** the workflow vs the single-agent baseline in
  `baseline.py` — one retrieve-and-write pass, same adapter, same
  corpus, same search tool and limit, same cited-output contract. The
  baseline has no critic, revisions, or gate; the asymmetry is the
  experimental variable and is documented wherever numbers appear.
- **Scoring is deterministic code** (`evals/scoring.py`): citation
  resolution, expected-evidence recall, abstention, and a documented
  composite success rule. One heuristic is admitted: claim support by
  lexical overlap with the cited note, labeled heuristic in code, docs,
  and artifacts. No LLM judge. (This replaces the plan's "human
  spot-check rubric" with the mechanical composite; the components are
  all stored per run so the composite never hides a cause.)
- **Full traces:** every run of both systems is persisted
  (`evals/results/<session>/runs.jsonl`) with per-step outputs, tool
  calls including allowlist denials (via a recording gateway wrapper),
  the graph's structured `events`, critic verdicts, tokens (estimated
  and, for Ollama, server-reported), latency, scores, and failure
  labels.
- **Failure labels:** every failed run is labeled by the rule-based
  classifier in `evals/labels.py` using the MAST taxonomy
  (arXiv:2503.13657), with the rubric and adaptations in
  `evals/FAILURE_LABELS.md` — including one explicit non-MAST extension
  (`infrastructure/tool_or_model_failure`) rather than a force-fit.
- **Sessions run:** deterministic fake (the CI baseline) plus real
  qwen3-vl:8b-instruct sessions on both fleet Ollama hosts (Mac M2 and
  RTX 5080 roles), the full 40 tasks × both systems on each. Headline:
  75% vs 75% task success on both hosts; the workflow costs ~40% more
  tokens and ~2.2× the latency. Published in the README win or lose —
  it was a tie.
- **CI gate:** `.github/workflows/ci.yml` runs the test suite and
  `make eval-gate`, which re-runs the fake session against
  `evals/gate_thresholds.json` (recorded from the Stage 5 fake session;
  exact floors, safe because the fake is deterministic) and then
  requires the gate to *fail* on a deliberately regressed analyst
  (citation markers stripped). The proof is committed at
  `evals/results/gate-proof.txt`.
- **Harness transport note:** eval runs drive the workflow through the
  in-process tool gateway (wrapped for recording), not MCP. Retrieval
  is the identical function over the identical corpus; the MCP path
  keeps its own tests.

## 10. Repo layout (v1)

```
.                              # repo root = this folder
├── PLAN.md  TEARDOWN.md  SPEC.md
├── README.md  CHANGELOG.md  CONTRIBUTING.md  LICENSE  .editorconfig  .gitignore
├── Makefile  pyproject.toml  docker-compose.yml
├── data/corpus/               # sample notes (Stage 1, authored in-repo)
├── docs/                      # ADRs and deep-dives (grows by stage)
├── src/multiagent_platform/
│   ├── state.py               # TypedDict state + Pydantic boundary models
│   ├── corpus.py              # corpus loading + keyword search
│   ├── models.py              # model adapter protocol + deterministic fake adapter
│   ├── ollama.py              # Ollama adapter (Stage 2): validated JSON model calls
│   ├── config.py              # environment settings + adapter factory (Stage 2)
│   ├── reliability.py         # Budgets + transient-retry policy (Stage 4)
│   ├── tools.py               # tool allowlists + local gateway (Stage 2)
│   ├── mcp_server.py          # MCP server for the corpus tools (Stage 2)
│   ├── mcp_client.py          # MCP client gateway (Stage 2)
│   ├── nodes.py               # supervisor / researcher / analyst / critic / approval
│   ├── graph.py               # graph assembly + checkpointer helpers
│   ├── cli.py                 # command-line demo entry point
│   ├── api.py                 # FastAPI service: runs, SSE stream, decisions (Stage 3)
│   ├── baseline.py            # single-agent baseline (Stage 5)
│   └── evals/                 # eval harness: tasks, recording gateway,
│                              # scorers, MAST labels, runner, gate (Stage 5)
├── evals/                     # golden tasks, design docs, results (Stage 5)
├── .github/workflows/         # CI: tests + eval gate (Stage 5)
├── web/                       # React + TypeScript approval UI (Stage 3)
└── tests/
    ├── test_smoke.py
    ├── test_checkpoint_resume.py
    ├── test_adapters.py           # Stage 2
    ├── test_mcp_tools.py          # Stage 2
    ├── test_postgres_checkpoint.py  # Stage 2, runs when a DSN is provided
    ├── test_api.py                # Stage 3, API lifecycle + SSE + gate decisions
    ├── test_reliability.py        # Stage 4, fault-injection failure-recovery suite
    └── test_evals.py              # Stage 5, golden set + baseline + scorers + gate
```

## 11. Out of scope for v1

- Linh's real databases (HumanKnowledge / WorldStats / World Monitor) — sample
  corpus only until a later stage.
- Authentication for the API/UI (the local API is unauthenticated in v1,
  localhost-only, flagged in the README),
  GitHub upload / release (shipped in Stage 6
  as v1.0.0, Dec 2026). (The MCP server and the Ollama adapter moved out of this
  list in Stage 2 — both are built and verified; the Stage 4 reliability
  pack — budgets, retries, loop detection, failure-recovery suite — moved
  out in Stage 4, also built and verified; the Stage 5 eval harness —
  golden set, baseline, scorers, MAST labels, CI gate — moved out in
  Stage 5, also built and verified.)
- Frontier-model integrations and Langfuse wiring (adapter interface is ready).
- A long-lived remote (HTTP) MCP server; Stage 2 uses per-call stdio.
- Multi-question batch runs, user accounts, any hosted deployment.

## 12. Toolchain (recorded Dec 24, 2026, Mac M1)

- macOS, user `vision`, host Mac-M1
- Python 3.12.16 (Homebrew, /opt/homebrew/bin/python3.12) — project venv;
  system python3 is 3.9.6 and is NOT used (LangGraph 1.3 needs >= 3.11)
- Node v24.14.0 (Stage 3), git 2.54.0 (Apple Git-157)
- Dependencies pinned in pyproject.toml: langgraph 1.3.x,
  langgraph-checkpoint-sqlite 3.x, pydantic 2.x, pytest, ruff (dev)
- Stage 2 additions (Dec 24, 2026): httpx 0.29, mcp Python SDK 1.30
  (pinned `<2`: the 2.x SDK renamed FastMCP and changed APIs),
  langgraph-checkpoint-postgres 3.3 + psycopg 3.3 (optional `postgres`
  extra), Docker Desktop on the M1 (daemon started for the Postgres
  verification; compose service postgres:16)
- Stage 3 additions (Dec 24, 2026): FastAPI + uvicorn (optional `api`
  extra), React 19 + Vite 6 + TypeScript 5.8 under `web/` (Node v24.14.0,
  npm 11.9); `npm run build` (tsc strict + vite) verified clean; the
  approval UI was verified in headless Chrome on the M1 against the live
  API, screenshot at `docs/approval-ui.png`
- Stage 4 additions (Dec 24, 2026): no new dependencies — budgets, the
  retry policy, and loop detection are implemented with the standard
  library plus the existing httpx/langgraph stack. Suite after Stage 4:
  36 passed + 1 skipped (Postgres DSN test) on the M1; the
  fault-injection file runs in ~3s with zero-delay test policies
- Stage 5 additions (Dec 24, 2026): no new dependencies — the eval
  harness is stdlib + pydantic over the existing stack. Suite after
  Stage 5: 55 passed + 1 skipped on the M1. Real-model eval sessions
  were executed from the M1 against both fleet Ollama hosts
  (qwen3-vl:8b-instruct, temperature 0), in per-task-group chunks
  merged with the runner's own summarize/render functions, after two
  infrastructure incidents documented in the stage report (a
  macOS Local Network denial for orphaned background processes, and
  half-open connections on the M2's Ethernet path; the Wi-Fi address
  was used for the M2 session).
