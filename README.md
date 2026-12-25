# Multi-Agent Platform, Hardened

**A LangGraph multi-agent workflow — research, critique, cited synthesis — with durable checkpointing, a human approval gate, MCP tools with per-agent allowlists, and citations that are verified mechanically, not trusted. Runs offline with a deterministic adapter, or against real local models via Ollama.**

![Python >=3.11](https://img.shields.io/badge/python-%3E%3D3.11-blue)
![LangGraph 1.3](https://img.shields.io/badge/langgraph-1.3-blue)

## Results at a glance

Benchmarked against a single-agent baseline on a 40-task golden set
(qwen3-vl:8b-instruct, temperature 0, local Ollama hosts, Dec 24, 2026):

| System | Task success | Citations resolved | Evidence recall | Tokens/task | Latency/task |
|---|---|---|---|---|---|
| Multi-agent | 75% (30/40) | 100% | 95% | ~689 | 1.6-4.4 s |
| Single-agent | 75% (30/40) | 100% | 95% | 489 | 0.65-2.0 s |

An honest tie on success: the multi-agent machinery costs ~40% more
tokens and ~2.2x the latency, and buys the approval gate, the budgets,
the durable checkpoint, and independent citation verification. Full
tables, MAST failure labels, and traces are in
[Eval results](#eval-results-stage-5).

## Why this exists

Most multi-agent demos are two chatbots passing messages until one of them sounds confident. They have no durable state, no approval gate, no budget, and no way to prove the output is right. This repository is the opposite exercise: **one** real workflow, built to the standard a production system is judged by.

It answers a research question over a corpus and produces a synthesis in which **every claim carries a citation, and a critic node verifies — deterministically, in code — that every citation resolves to evidence that was actually retrieved.** A human approves the result before it is final. The run can be paused, the process killed, and the run resumed from its checkpoint — SQLite by default, Postgres via Docker — by a different process. The default run is offline with a deterministic model adapter: no API key, no network. The same graph also runs against real local models (Ollama), with every model response validated as JSON through Pydantic schemas before it can enter state.

What it proves, concretely:

- **Durable execution** — checkpointed state at every step (SQLite or Postgres), with tests that resume a paused run in a new graph instance against both stores.
- **Human-in-the-loop as a mechanism** — a LangGraph `interrupt()` gate, not an `input()` prompt; driven from the CLI or the React approval UI (Stage 3), both resuming the same durable checkpoint.
- **Guardrails in code, not prompts** — citation verification, revision limits, and recursion limits are enforced by the graph, not requested from the model.
- **Budgets, retries, and loop detection (Stage 4)** — every run carries token, step, wall-clock, and revision budgets that the supervisor checks at every visit. Transient tool and model-transport failures are retried with backoff; deterministic failures (schema validation, allowlist denials, HTTP 4xx) never are. An analyst that stops making progress is stopped as `loop_detected`. Every failure ends in an explicit terminal status with the reason recorded in the checkpoint — never a hang, never a silent truncation — and a fault-injection test suite proves each path (see the reliability table under Quickstart).
- **Typed hand-offs** — Pydantic models validate every structured payload crossing a node boundary, including real model output: malformed output is retried a bounded number of times, then the run fails cleanly.
- **Tools through MCP, with allowlists** — the researcher calls corpus tools through an in-repo MCP server (stdio); a per-agent allowlist is enforced before any tool runs, and a test proves a non-allowlisted call is refused.
- **A model interface, not a model dependency** — agents run against a small adapter protocol; the deterministic fake adapter ships in the box, and an Ollama adapter runs the same graph on real local models.
- **An eval that can fail (Stage 5)** — a 40-task golden set (including distractor-resistance and unanswerable questions), deterministic scorers, a single-agent baseline, MAST failure labels on every failed run, and a CI gate that is *proven* to catch a deliberately regressed prompt. The headline table is below, published win or lose.

## Architecture

```mermaid
flowchart LR
    START([Question]) --> S[Supervisor<br/>plan + route]
    S -->|no evidence| R[Researcher<br/>search_corpus via MCP]
    S -->|evidence, no draft| A[Analyst<br/>cited synthesis]
    S -->|draft, no verdict| C[Critic<br/>verify citations]
    S -->|verdict passed| H[Approval<br/>interrupt: human decides]
    R --> S
    A --> S
    C -->|failed, revisions left| S
    H -->|approved| S
    S -->|approved / rejected / failed| END([Final synthesis])
```

Routing is deterministic code over typed state — the supervisor never guesses. The critic can send a draft back to the analyst at most twice (`MAX_REVISIONS`); a third failure ends the run as `failed_critique` with the issues recorded.

## Quickstart

Requires Python 3.11+ (developed on 3.12). Everything runs offline.

```bash
make setup   # create .venv and install the project with dev tools
make demo    # run the workflow end to end on the sample question
make test    # run the test suite
```

To run the same graph against a real local model, point it at any Ollama
server on your own network — switching hosts is one environment variable:

```bash
# A Mac running Ollama:
MODEL_PROVIDER=ollama OLLAMA_BASE_URL=http://<host>:11434 MODEL_NAME=qwen3-vl:8b-instruct make demo
# A Windows GPU PC running Ollama: same command, that host's address.
```

To checkpoint into Postgres instead of SQLite:

```bash
docker compose up -d   # local Postgres, trust auth on localhost, no password in the repo
CHECKPOINT_BACKEND=postgres POSTGRES_DSN=postgresql://multiagent@localhost:5432/multiagent \
  .venv/bin/python -m multiagent_platform.cli "How do honey bees survive the winter?"
```

Configuration comes from the environment only — see `.env.example`. No
secrets live in this repository.

### Budgets and failure behavior (Stage 4)

Every run carries four budgets — **tokens, steps, wall-clock seconds, and
critic revision rounds** — checked by the supervisor at every visit.
Defaults are 20,000 tokens, 50 steps, 600 seconds, and 2 revisions; set
them with the `BUDGET_*` environment variables, the matching CLI flags
(`--max-tokens`, `--max-steps`, `--max-seconds`, `--max-revisions`), or
per-run fields on `POST /api/runs`. Try the token budget:

```bash
.venv/bin/python -m multiagent_platform.cli "How do honey bees survive the winter?" --max-tokens 10
```

```text
Trace:
  - supervisor: planned
  - researcher: 4 notes retrieved
  - supervisor: budget exceeded (tokens (limit 10, used 195))
Status: budget_exceeded
Reason: budget_exceeded: tokens (limit 10, used 195)
```

The run stops, publishes nothing, exits with code 3, and its checkpoint
stays on disk for inspection. The full failure contract:

| Failure | Behavior | Terminal status |
|---|---|---|
| Token, step, or wall-clock budget exhausted | Supervisor stops the run at its next visit; the checkpoint stays inspectable | `budget_exceeded` (the reason names the budget) |
| Analyst produces an unchanged draft after a failed critique | Detected as a no-progress loop, before revisions run out | `loop_detected` |
| Critic keeps failing and the revision budget runs out | Draft returned at most `max_revisions` times | `failed_critique` |
| Transient tool failure (timeout, transport, HTTP 5xx) | Retried with backoff (3 attempts by default); attempts are recorded in the trace and the structured events log | the run continues, or `error` after the last attempt |
| Tool failure after retries | The run ends with the failure recorded | `error` (`tool_error: ...`) |
| Allowlist denial | Never retried — it is a programming error and propagates immediately | — (raised) |
| Model output never validates | Bounded retries inside the adapter, then a clean failure | `error` (`model_output: ...`) |
| Model endpoint unreachable | The same clean failure path; the CLI exits 2 and the API surfaces the reason as the run's error | `error` |
| Human rejects at the gate | Nothing is published | `rejected` |

### Approval UI

The human gate has a web UI (Stage 3): a FastAPI service wraps the graph,
streams node events over Server-Sent Events, and serves a React/TypeScript
approval app. The API never edits graph state — an approve/reject decision
is delivered only by resuming the graph at its interrupt, exactly as the
CLI does.

```bash
make setup        # now also installs the API dependencies
make web-install  # install the frontend dependencies (Node 18+)
make web-build    # build the frontend into web/dist
make api          # serve API + built UI on http://127.0.0.1:8000
```

Open http://127.0.0.1:8000, ask the sample question, and the run pauses at
the approval screen below. For frontend development, `make web-dev` runs
Vite with the API proxied. A run can be deep-linked with `?run=<run_id>`,
which reattaches the UI to a run started elsewhere (the CLI, a test, a
previous session).

## Demo

`make demo` asks *"How do honey bees survive the winter?"* against the sample corpus in `data/corpus/`. The run pauses at the approval gate, prints the payload a human reviewer would see, auto-approves (it is a demo), and finishes:

```text
$ make demo
Approval gate reached. Payload for the human reviewer:
{
  "question": "How do honey bees survive the winter?",
  "draft": "Honey bees survive cold weather by forming a tight cluster around the queen and shivering their flight muscles to generate heat. [winter-cluster]\nA colony survives winter by eating honey it stored in the comb during the summer, and a colony that runs out of honey starves even in mild weather. [honey-stores]\n... [varroa-and-winter]\n... [moisture-and-ventilation]",
  "citations": [
    "winter-cluster",
    "honey-stores",
    "varroa-and-winter",
    "moisture-and-ventilation"
  ],
  "critique": {
    "passed": true,
    "issues": [],
    "checked_claims": 4
  }
}

Auto-approving for the demo (use --stop-at-approval to pause instead).
Trace:
  - supervisor: planned
  - researcher: 4 notes retrieved
  - supervisor
  - analyst: draft composed
  - supervisor
  - critic: passed
  - supervisor
  - approval: approved by human
  - supervisor
Status: approved
Tokens used (adapter estimate): 357

Final synthesis:
Honey bees survive cold weather by forming a tight cluster around the queen and shivering their flight muscles to generate heat. [winter-cluster]
A colony survives winter by eating honey it stored in the comb during the summer, and a colony that runs out of honey starves even in mild weather. [honey-stores]
Colonies carrying many varroa mites enter winter with damaged, short-lived bees and often collapse before spring even with full honey stores. [varroa-and-winter]
Cold alone rarely kills a healthy colony; condensation dripping onto the cluster is more dangerous, so hives need ventilation that lets moist air escape. [moisture-and-ventilation]
```

To work the gate yourself, across two processes:

```bash
.venv/bin/python -m multiagent_platform.cli "How do honey bees survive the winter?" --stop-at-approval
.venv/bin/python -m multiagent_platform.cli --resume --approve
```

The second command resumes from the same SQLite checkpoint file — the first process is gone by then. That is the point.

### The approval screen (Stage 3)

The same gate, in the browser. This screenshot is a real run, paused at the
gate — the draft with its citation chips, the evidence each citation
resolves to, the critic's verdict, and the decision the human is about to
make:

![Approval screen: a run paused at the human gate](docs/approval-ui.png)

### Real-model runs (Stage 2)

The same graph, run from a Mac M1 against two Ollama servers on the
author's home fleet, sample question *"How do honey bees survive the
winter?"*, Dec 24, 2026. Both runs retrieved evidence through the MCP
server, passed the critic, and were approved at the gate:

| Host | Model | Wall-clock | Tokens (reported by Ollama) | Critic |
|---|---|---|---|---|
| Mac M2 Ollama | qwen3-vl:8b-instruct | 15.6 s | 630 | passed — 4 claims |
| RTX 5080 Ollama (Windows PC) | qwen3-vl:8b-instruct | 14.1 s | 625 | passed — 4 claims |

At this prompt size the wall-clock is dominated by orchestration, not
generation, so the GPU's speed advantage barely shows — the table reports
what was measured, not what the hardware could do on a larger workload.
The two models also behaved differently: the Mac M2 run's draft followed
the corpus claim wording closely, while the RTX 5080 run reworded its
claims and selected a different fourth note. Final synthesis from the
RTX 5080 run, verbatim:

```text
Honey bees survive the winter by eating honey stored in the comb during the summer. [honey-stores]
Honey bees survive cold weather by forming a tight cluster around the queen and shivering their flight muscles to generate heat. [winter-cluster]
Colonies carrying many varroa mites often collapse before spring even with full honey stores. [varroa-and-winter]
The queen stays protected at the warm center of the cluster and largely stops laying eggs in midwinter, which cuts the colony's food needs until days lengthen. [queen-in-winter]
```

## Eval results (Stage 5)

The workflow is benchmarked against a **single-agent baseline** — one
retrieve-and-write pass with the same model, the same corpus, the same
search tool, and the same output contract, but no supervisor, no critic,
no revisions, and no approval gate. The golden set is 40 tasks over the
20-note corpus: 19 straightforward, 7 multi-note, 6 distractor-resistance
(questions whose tempting note is a planted distractor), and 8
unanswerable (success = abstention). Scoring is deterministic code —
citation resolution, expected-evidence recall, a heuristic lexical
claim-support check — never an LLM judge. Full traces for every run are
in [`evals/results/`](evals/results/); the set, the scorers, and the
fairness contract are documented in [`evals/README.md`](evals/README.md).

Real-model sessions, qwen3-vl:8b-instruct (temperature 0), Dec 24, 2026,
40 tasks × both systems on each host:

| Host | System | Task success | Citations resolved | Evidence recall | Tokens/task (reported) | Latency/task |
|---|---|---|---|---|---|---|
| Mac M2 Ollama | Multi-agent | 75% (30/40) | 100% | 95% | 689 | 4.4 s |
| Mac M2 Ollama | Single-agent | 75% (30/40) | 100% | 95% | 489 | 2.0 s |
| RTX 5080 Ollama | Multi-agent | 75% (30/40) | 100% | 95% | 682 | 1.6 s |
| RTX 5080 Ollama | Single-agent | 75% (30/40) | 100% | 95% | 489 | 0.65 s |

**The honest reading:** on this corpus and this model, the multi-agent
workflow *ties* the baseline on task success and pays for its machinery
with ~40% more tokens and ~2.2× the latency. Two structural reasons:
retrieval is shared, so both systems usually work from the same
evidence; and the adapter's output schema already forces every draft's
citations to resolve, which does much of the work the critic exists to
check. What the extra machinery buys is not visible in a success rate:
the approval gate, the budgets, the durable checkpoint, and a critic
that verifies independently of the model's output contract. Whether
that trade is worth it depends on what a wrong answer costs you — the
table exists so the reader can judge with real numbers.

Failure labels (MAST taxonomy, applied by a rule-based classifier over
the saved traces; identical on both hosts):

| Cluster / mode | Multi-agent | Single-agent |
|---|---|---|
| specification_issues / disobedience_to_task_specification | 1 | 1 |
| specification_issues / step_repetition | 1 | 0 |
| task_verification_failures / incorrect_verification (multi) · no_or_incomplete_verification (single) | 2 | 2 |
| infrastructure / tool_or_model_failure *(extension, not MAST)* | 7 | 8 |

The dominant failure is abstention. Both systems score **0/8 on
unanswerable questions**, and the traces show why: the model often
responds to an uncovered question with an *empty* sentence list — an
abstention impulse the compose schema (at least one sentence, every
sentence cited) cannot express, so the run ends as a model-output
error. The workflow additionally dies on the graph recursion limit
when retrieval returns nothing (the researcher loops), where the
baseline degrades to silence — which the scorers count as an
abstention. These are design findings, and they are recorded as such
in `evals/FAILURE_LABELS.md`.

With the deterministic fake adapter the systems are nearly
indistinguishable (multi-agent 72.5%, single-agent 75%): identical
retrieval and verbatim-claim drafts leave only the unanswerable and
distractor behaviors to differ. That session is the CI baseline —
`make eval-gate` re-runs it and fails on regression, and the gate is
proven against a deliberately citation-stripped analyst variant in
`evals/results/gate-proof.txt`.

## Project layout

```text
.
├── PLAN.md / TEARDOWN.md / SPEC.md   # plan, competitive teardown, and the v1 spec
├── Makefile                          # setup / test / lint / demo / api / web-*
├── pyproject.toml                    # packaging, pytest, and ruff configuration
├── docker-compose.yml                # Postgres checkpointer service (trust auth, no password)
├── .env.example                      # placeholder config; real values come from the environment
├── data/corpus/                      # sample notes the demo researches over
├── docs/                             # ADRs and deep-dives, added per stage
├── src/multiagent_platform/
│   ├── state.py                      # TypedDict graph state + Pydantic boundary models
│   ├── corpus.py                     # corpus loading and keyword retrieval
│   ├── models.py                     # model adapter protocol + deterministic fake adapter
│   ├── ollama.py                     # Ollama adapter: JSON-validated real-model calls
│   ├── config.py                     # environment-based settings + adapter factory
│   ├── reliability.py                # Stage 4: run budgets + transient-retry policy
│   ├── tools.py                      # per-agent tool allowlists + local gateway
│   ├── mcp_server.py                 # MCP server exposing the corpus tools (stdio)
│   ├── mcp_client.py                 # MCP client gateway used by the researcher
│   ├── nodes.py                      # supervisor, researcher, analyst, critic, approval
│   ├── graph.py                      # graph assembly + SQLite/Postgres checkpointer helpers
│   ├── cli.py                        # the command-line demo
│   ├── api.py                        # FastAPI service: runs, SSE trace stream, decisions
│   ├── baseline.py                   # Stage 5: the single-agent comparator
│   └── evals/                        # Stage 5: tasks, scorers, MAST labels, runner, gate
├── evals/                            # Stage 5: golden tasks, design docs, results, gate thresholds
├── .github/workflows/ci.yml          # CI: test suite + eval gate
├── web/                              # React + TypeScript approval UI (Vite)
│   └── src/                          # run panel, live pipeline view, approval screen
└── tests/
    ├── test_smoke.py                 # end-to-end behavior: gate, approval, rejection
    ├── test_api.py                   # Stage 3: API run lifecycle, SSE stream, gate decisions
    ├── test_checkpoint_resume.py     # restart-resume proof against a real SQLite file
    ├── test_adapters.py              # adapter contract + malformed-output retry/failure
    ├── test_mcp_tools.py             # allowlist allow/deny + the real MCP stdio path
    ├── test_reliability.py           # Stage 4: fault-injection failure-recovery suite
    ├── test_evals.py                 # Stage 5: golden set, baseline, scorers, labels, gate
    └── test_postgres_checkpoint.py   # Postgres resume proof (runs when a DSN is provided)
```

## Design decisions

- **LangGraph, supervisor pattern written directly as a graph.** LangChain now recommends the supervisor-via-tools pattern over its prebuilt supervisor library; more importantly, explicit edges make routing inspectable and testable. The full framework comparison — LangGraph vs CrewAI vs AutoGen/AG2 vs OpenAI Agents SDK vs LlamaIndex Workflows, and the gaps this repo exploits — is in [TEARDOWN.md](TEARDOWN.md).
- **Deterministic fake model first.** A reviewer can run everything with no key and get the same output every time; tests assert behavior, not vibes. The Ollama adapter implements the same protocol for real local models.
- **Real model output is validated, not trusted.** The Ollama adapter requires JSON, validates it against Pydantic schemas, and checks that every citation resolves to retrieved evidence — bounded retries, then a clean failure. Nothing unvalidated enters state.
- **Tools are called through MCP, behind allowlists.** The researcher's retrieval goes through the in-repo MCP server over stdio, and the gateway refuses any call that is not on the calling agent's allowlist — enforced in code and covered by tests, not by prompt instructions.
- **No secrets in the repo.** Configuration is environment variables with a committed `.env.example` of placeholders; the local Postgres uses trust auth so not even a dev password is stored.
- **Failures are statuses, not stack traces.** Budgets, loop detection, and exhausted retries terminate runs with explicit statuses and a recorded reason in the checkpoint (`budget_exceeded`, `loop_detected`, `error`), and the retry policy retries only failures that could plausibly succeed on a second attempt. The fault-injection suite in `tests/test_reliability.py` drives each failure mode with stubs and asserts the terminal status, not just an exception type.
- **Citations checked by code.** The critic is not an LLM grading another LLM. It checks, mechanically, that every claim sentence cites evidence and every citation resolves.
- **Streaming is SSE, and the API is a wrapper, not a second system.** Node events flow one way (server -> client), decisions arrive as ordinary POSTs, so Server-Sent Events suffice and no WebSocket channel goes unused. The API holds no workflow logic: starting, pausing, and deciding all happen inside the graph and its checkpoints.
- **State is JSON-native; models validate at the boundary.** Checkpoints stay trivially serializable, and malformed hand-offs raise instead of silently entering state.
- The binding specification — state schema, allowlists, budgets, eval plan, and the quality bar for this repo — is [SPEC.md](SPEC.md).

## Roadmap

All six build stages are complete and shipped as v1.0.0:

- **Stage 0+1:** teardown + spec, walking skeleton — typed state, supervisor graph, fake adapter, sample corpus, SQLite checkpointing, HITL interrupt, smoke + resume tests.
- **Stage 2:** real Ollama adapter with schema-validated output and bounded retries, MCP tool server + client gateway with per-agent allowlists, Postgres checkpointer verified against a real database, fleet runs against two Ollama hosts.
- **Stage 3:** FastAPI service (run management, SSE trace streaming, gate decisions through the graph's resume contract) and a React/TypeScript approval UI — live pipeline view, approval screen with cited draft + evidence + critic verdict, result and rejected states.
- **Stage 4:** reliability pack — per-run budgets (tokens, steps, wall-clock, revisions) enforced by the supervisor with a `budget_exceeded` terminal status, loop detection for no-progress revisions, retry-with-backoff for transient tool/model failures only, and a fault-injection failure-recovery test suite (tool errors, timeouts, stuck loops, unreachable endpoints). The approval UI shows the reliability terminal states distinctly.
- **Stage 5:** evals — a 40-task golden set over a corpus grown from 7 to 20 notes, a single-agent baseline under a documented fairness contract, deterministic scorers, MAST failure labels on every failed run, real-model sessions on two fleet hosts (headline table above), and a CI eval gate proven against a deliberately regressed analyst prompt.
- **Stage 6:** history hygiene (full-history secrets scan before the first push), final polish, and this v1.0.0 public release.

Future work (not built, not promised):

- An abstention path in the output contract, so unanswerable questions end as abstentions instead of schema errors — the eval's main finding.
- Semantic retrieval in place of keyword scoring over the sample corpus.
- A long-lived remote (HTTP) MCP server instead of stdio spawned per call.
- A recorded terminal demo (asciinema/GIF) alongside the approval screenshot.
- Optional Langfuse tracing export; the adapter interface is ready.

## Limitations

Honest list, as of v1.0.0:

- The default model is still a deterministic fake whose drafts are assembled from corpus claims — that is what makes the default demo reproducible. The Ollama adapter generates real prose, but it is constrained to the retrieved evidence, and on a 20-note corpus its drafts necessarily stay close to the source claims.
- Retrieval is keyword scoring over twenty short sample notes. It is transparent and testable; it is not semantic search.
- Neither system can abstain. The compose schema requires at least one cited sentence, so a model that (correctly) finds nothing to say produces a schema error instead of an abstention, and the workflow loops on empty retrieval until the recursion limit. The eval quantifies this (0/8 unanswerable for both systems); fixing it means an abstention path in the output contract, which is future work, not a knob.
- The eval's claim-support score is a lexical-overlap heuristic: it catches claims their citations do not back, and it also penalizes honest paraphrase. It is labeled heuristic everywhere it appears.
- The eval corpus is small and the model is one 8B local model at temperature 0; the two hosts agreeing almost exactly says the harness is stable, not that the numbers generalize to other corpora or frontier models.
- The MCP server uses stdio transport, spawned per tool call. A long-lived remote (HTTP) MCP server is roadmap, not built.
- The API has **no authentication** and binds to localhost: it is a local development and demo server, not a hosted service. Do not expose it to a network as-is. Runs and checkpoints are local files under `.checkpoints/`.
- Budgets are enforced per run (tokens, steps, wall-clock, revisions) and retries cover transient tool and model-transport failures, but there is no *cost* budget in currency: token counts are adapter estimates (or Ollama-reported), and no pricing table is applied. The wall-clock budget is checked at supervisor visits, not by preempting a node mid-flight — a single very long model call can overrun it, bounded by the adapter and tool timeouts. Loop detection covers the no-progress case (an unchanged draft after a failed critique); more exotic cycles are bounded by the step budget and the graph recursion limit.
- The Postgres path is verified locally via Docker (compose, trust auth). It has not been run against a managed/cloud Postgres.

## License

MIT — see [LICENSE](LICENSE).
