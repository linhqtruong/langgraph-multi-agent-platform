# Multi-Agent Platform, Hardened

**A LangGraph multi-agent workflow — research, critique, cited synthesis — with durable checkpointing, a human approval gate, enforced budgets, and citations that are verified mechanically, not trusted.**

![Python >=3.11](https://img.shields.io/badge/python-%3E%3D3.11-blue)
![LangGraph 1.3](https://img.shields.io/badge/langgraph-1.3-blue)

## Why this exists

Most multi-agent demos are two chatbots passing messages until one of them sounds confident. They have no durable state, no approval gate, no budget, and no way to prove the output is right. This repository is the opposite exercise: **one** real workflow, built to the standard a production system is judged by.

It answers a research question over a corpus and produces a synthesis in which **every claim carries a citation, and a critic node verifies — deterministically, in code — that every citation resolves to evidence that was actually retrieved.** A human approves the result before it is final. The run can be paused, the process killed, and the run resumed from its SQLite checkpoint by a different process. All of it runs offline with a deterministic model adapter: no API key, no network.

What it proves, concretely:

- **Durable execution** — checkpointed state at every step (SQLite now, Postgres next), with a test that resumes a paused run in a new graph instance.
- **Human-in-the-loop as a mechanism** — a LangGraph `interrupt()` gate, not an `input()` prompt.
- **Guardrails in code, not prompts** — citation verification, revision limits, and recursion limits are enforced by the graph, not requested from the model.
- **Typed hand-offs** — Pydantic models validate every structured payload crossing a node boundary.
- **A model interface, not a model dependency** — agents run against a small adapter protocol; the deterministic fake adapter ships in the box, real models plug in behind it.

## Architecture

```mermaid
flowchart LR
    START([Question]) --> S[Supervisor<br/>plan + route]
    S -->|no evidence| R[Researcher<br/>search_corpus]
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

## Project layout

```text
.
├── PLAN.md / TEARDOWN.md / SPEC.md   # plan, competitive teardown, and the v1 spec
├── Makefile                          # setup / test / lint / demo
├── pyproject.toml                    # packaging, pytest, and ruff configuration
├── docker-compose.yml                # Postgres for the Stage 2 checkpointer (unused in Stage 1)
├── data/corpus/                      # sample notes the demo researches over
├── docs/                             # ADRs and deep-dives, added per stage
├── src/multiagent_platform/
│   ├── state.py                      # TypedDict graph state + Pydantic boundary models
│   ├── corpus.py                     # corpus loading and the researcher's retrieval tools
│   ├── models.py                     # model adapter protocol + deterministic fake adapter
│   ├── nodes.py                      # supervisor, researcher, analyst, critic, approval
│   ├── graph.py                      # graph assembly + checkpointer helpers
│   └── cli.py                        # the command-line demo
└── tests/
    ├── test_smoke.py                 # end-to-end behavior: gate, approval, rejection
    └── test_checkpoint_resume.py     # restart-resume proof against a real SQLite file
```

## Design decisions

- **LangGraph, supervisor pattern written directly as a graph.** LangChain now recommends the supervisor-via-tools pattern over its prebuilt supervisor library; more importantly, explicit edges make routing inspectable and testable. The full framework comparison — LangGraph vs CrewAI vs AutoGen/AG2 vs OpenAI Agents SDK vs LlamaIndex Workflows, and the gaps this repo exploits — is in [TEARDOWN.md](TEARDOWN.md).
- **Deterministic fake model first.** A reviewer can run everything with no key and get the same output every time; tests assert behavior, not vibes. Real adapters (Ollama first) implement the same protocol.
- **Citations checked by code.** The critic is not an LLM grading another LLM. It checks, mechanically, that every claim sentence cites evidence and every citation resolves.
- **State is JSON-native; models validate at the boundary.** Checkpoints stay trivially serializable, and malformed hand-offs raise instead of silently entering state.
- The binding specification — state schema, allowlists, budgets, eval plan, and the quality bar for this repo — is [SPEC.md](SPEC.md).

## Roadmap

- **Stage 1 (this commit):** walking skeleton — typed state, supervisor graph, fake adapter, sample corpus, SQLite checkpointing, HITL interrupt, smoke + resume tests.
- **Stage 2:** real agents behind the adapter (Ollama local-first), MCP tool server with per-agent allowlists, Postgres checkpointer.
- **Stage 3:** React/TypeScript approval UI with streaming.
- **Stage 4:** reliability pack — retries with backoff, per-node token/cost budgets enforced, failure-recovery test suite (tool errors, timeouts, stuck loops).
- **Stage 5:** evals — a 30–50 task golden set and the headline table: this workflow vs a single-agent baseline (success %, cost/task, latency), gated in CI.
- **Stage 6:** polish and public release.

## Limitations

Honest list, as of Stage 1:

- The model is a deterministic fake. Drafts are assembled from corpus claims, not generated prose. This is deliberate — Stage 1 proves the machinery — but it means output quality says nothing about LLM quality yet.
- Retrieval is keyword scoring over seven short sample notes. It is transparent and testable; it is not semantic search.
- Approval happens on the command line. The UI is Stage 3.
- Budgets are partially enforced: revision and recursion limits are live; token/cost budgets are tracked in state and enforced in Stage 4.
- Eval results do not exist yet. The eval table arrives with Stage 5 and will be published win or lose.

## License

MIT — see [LICENSE](LICENSE).
