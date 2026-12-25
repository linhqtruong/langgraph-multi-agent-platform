# 06 — Multi-Agent Platform, Hardened — PLAN

Repo (proposed): `langgraph-multi-agent-platform` (keyword-rich for GitHub search)
Goal: the flagship Senior/Staff AI Engineer proof repo. Super-high quality or it does not get pinned.
Started: Dec 24, 2026. Owner: Linh Truong.

## Positioning (from Dec 24, 2026 deep research, project #6)
- Multi-agent orchestration with the exact vocabulary Dec 2026 postings use:
  LangGraph subgraphs, state schemas/reducers, checkpointing, interrupts, context engineering.
- Build a CLEAN-ROOM, open-source reference implementation of ONE real workflow,
  inspired by the AIMNOW architecture — do NOT publish AIMNOW product code.
- The multi-agent system must EARN its complexity: it is benchmarked against a
  single-agent baseline, and the README publishes the result honestly, win or lose.

## The one workflow (time-boxed — scope creep is the #1 risk)
Research -> Critique -> Cited Synthesis over a sample corpus shipped in-repo
(drawn from Linh's WorldStats / HumanKnowledge public data extracts):
1. Supervisor plans and routes
2. Researcher agent retrieves (MCP tools, per-agent allowlist)
3. Analyst agent drafts a synthesis with citations
4. Critic/Verifier agent checks citations, flags unsupported claims, can send work back
5. HUMAN APPROVAL interrupt before anything is "published" (HITL)

## Architecture
- LangGraph: supervisor + specialist subgraphs, typed state schemas + reducers
- Durable checkpointing (Postgres in Docker; SQLite for the zero-setup demo path)
- Streaming events; interrupts for approval; resume after restart (prove it in a test)
- Context engineering, explicit and documented: compaction, structured notes,
  sub-agent context isolation, per-node token budgets
- MCP tool layer built in-repo (minimal server, per-agent allowlists) — project #1 not built yet, so #6 carries its own
- Model routing: local-first via Ollama (M2 / RTX 5080 fleet), optional frontier API;
  NO API key required for the demo path
- Observability: Langfuse tracing (self-host optional) + local trace export in-repo

## Reliability (the "hardened" part)
- Retries with backoff, max-step and max-cost budgets per run, loop detection
- Failure-recovery test suite: tool errors, tool timeouts, stuck loops, bad model output
- Deterministic guardrails around the LLM (schema validation on every hand-off)

## Evals (non-negotiable)
- 30-50 golden tasks with expected citations/facts
- Headline table: multi-agent vs single-agent baseline — success %, cost/task, latency
- Run through a CI eval gate; a deliberately regressed prompt must be caught by the gate

## GitHub visibility package
- README per the house skeleton: pitch -> 90s demo GIF/video -> Mermaid architecture
  -> eval table -> what broke -> limitations -> Docker run in 3 commands -> cost/latency
- CI badge, tests, ADRs in docs/, CONTRIBUTING, LICENSE, GitHub topics,
  social-preview image, v1.0.0 release with notes
- Screenshots: trace view, approval UI, eval dashboard

## Build stages (each stage verified before the next starts)
0. Teardown + spec: LangGraph reference patterns, competitor multi-agent repos; write SPEC.md
1. Skeleton: repo, Docker Compose, state schema, supervisor graph, hello workflow end-to-end
2. Agents + MCP tools + checkpointing + restart-resume proof
3. HITL approval UI (React/TS) + streaming
4. Reliability pack: budgets, retries, loop detection, failure test suite green
5. Evals: golden set, single-agent baseline, headline table, CI gate
6. Polish: README, demo video, diagrams, docs/ADRs, release v1.0.0, upload to GitHub, pin

## Machines
- Code lives here (ForGitHub/06-multi-agent-platform-hardened) on the M1, Synology-synced, visible in VS Code
- Heavy runs (eval sweeps, local models): M2 Max hub + WindowWork RTX 5080
- This plan assumes game lanes stay paused; job lane unaffected
