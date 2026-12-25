# Changelog

## v1.0.0 — Dec 24, 2026

First public release. A LangGraph multi-agent workflow (supervisor →
researcher → analyst → critic → human approval gate) that produces a
cited synthesis over a sample corpus, with durable checkpointing,
MCP tools behind per-agent allowlists, enforced run budgets, and a
golden-set eval against a single-agent baseline.

Built in six verified stages:

- **Stage 0+1 — skeleton.** Competitive teardown (TEARDOWN.md) and the
  binding spec (SPEC.md); typed graph state, supervisor routing,
  deterministic fake model adapter, SQLite checkpointing, HITL
  `interrupt()` gate, restart-resume proof in tests.
- **Stage 2 — real models + MCP + Postgres.** Ollama adapter with
  Pydantic-validated JSON output and bounded retries; in-repo MCP server
  (stdio) with per-agent tool allowlists enforced in the gateway;
  Postgres checkpointer verified against a real database; the same graph
  run end-to-end against two local Ollama hosts.
- **Stage 3 — approval UI.** FastAPI service (run lifecycle, SSE trace
  streaming, decisions delivered only through the graph's resume
  contract) and a React/TypeScript approval UI: live pipeline view,
  approval screen with cited draft, evidence, and critic verdict.
- **Stage 4 — reliability pack.** Per-run budgets (tokens, steps,
  wall-clock, revisions) enforced by the supervisor; loop detection;
  retry-with-backoff for transient failures only; explicit terminal
  statuses for every failure mode; a fault-injection test suite that
  asserts terminal status, not just exceptions.
- **Stage 5 — evals.** 40-task golden set (straightforward, multi-note,
  distractor-resistance, unanswerable) over a 20-note corpus;
  deterministic scorers (citation resolution, evidence recall, heuristic
  claim support — never an LLM judge); a single-agent baseline under a
  documented fairness contract; MAST failure labels on every failed run;
  real-model sessions on two hosts. Headline result: an honest tie —
  75% task success for both systems, with the multi-agent workflow
  paying ~40% more tokens and ~2.2× latency for its gate, budgets,
  checkpoint, and independent verification. CI eval gate proven to
  catch a deliberately regressed (citation-stripped) analyst prompt.
- **Stage 6 — release.** Full-history secrets scan and history hygiene
  before the first push (a throwaway dev placeholder in the Stage 1
  docker-compose file was scrubbed from history; no real credentials
  were ever committed), README polish, this changelog, v1.0.0 tag and
  release.

Known limitations are listed honestly in the README (no abstention
path, keyword retrieval, unauthenticated localhost API, stdio MCP).
