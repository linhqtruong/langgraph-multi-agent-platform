# TEARDOWN — Multi-Agent Frameworks & Reference Repos (Stage 0)

Date: Dec 24, 2026. Scope: the leading multi-agent frameworks / reference repos as they
stand in Dec 2026, reviewed from their repos, docs, and independent 2026 comparisons.
Star counts are as reported by the sources cited at the bottom (Dec 2026 snapshots;
stars measure attention, not quality).

**IP boundary (applies to everything below):** architecture patterns, workflow shapes,
and vocabulary are reusable. Code, prompts, READMEs, and assets of these projects are
NOT copied — this repo is a clean-room implementation; only the LangGraph library
itself is used as a dependency (MIT).

## Comparison table

| Project | Pattern | State / checkpointing | HITL | Evals | Stars (Dec 2026) | README / docs quality |
|---|---|---|---|---|---|---|
| **LangGraph** (langchain-ai/langgraph, v1.3.5, Dec 18 2026) | Explicit graph: nodes, edges, conditional routing; supervisor via tools is now the recommended multi-agent pattern (the `langgraph-supervisor` library is in maintenance-for-compat mode) | First-class: checkpointers (InMemory / SqliteSaver / PostgresSaver), state saved every super-step, time-travel/replay | First-class: `interrupt()` + `Command(resume=...)`, requires checkpointer + thread_id | None built in. LangSmith (commercial) is the observability/eval path; OSS examples ship no golden sets or baselines | ~46.5k | Strong docs, strong README; steep learning curve is the common complaint ("more lines of orchestration than business logic" in simple builds) |
| **CrewAI** (crewAIInc/crewAI, 1.15.x) | Role-based **Crews** (role/goal/backstory, sequential or manager-led) + **Flows** (event-driven, deterministic) | Flow state is a Pydantic model; checkpointing exists but state is largely task outputs + logs, not a replayable state object | Human review supported in tasks/Flows, not a durable pause/resume primitive of the graph itself | None in the framework or the examples repo (crewAI-examples, ~6.2k stars): no golden sets, no baselines, no scores in READMEs | ~62k | Best-in-class onboarding README (scaffold CLI, JSONC config); examples are many but shallow and demo-grade |
| **Microsoft AutoGen → Microsoft Agent Framework / AG2** | Conversation / group-chat: agents take turns, a manager picks the next speaker | Conversation history IS the state; per-session only, no durable checkpoint/resume story | Human input via user-proxy agent in the conversation loop | None built in; debugging = reading transcripts | AutoGen ~62k (frozen) | **AutoGen is archived/maintenance-only (Microsoft, late 2025; repo archived Nov 2026 per multiple Dec 2026 sources).** Successor: Microsoft Agent Framework 1.0 (Apr 2026). Community fork **AG2** v1.0 (Jul 2026) continues the conversational line. Docs split across three projects is a recurring complaint |
| **OpenAI Agents SDK** (openai/openai-agents-python, ~0.26, Nov 2026) | Minimal primitives: Agent, **handoffs** (delegation as a tool call), agents-as-tools, guardrails | Sessions only (conversation history); no durable graph checkpointing / crash-resume | Built-in approval mechanisms for tool calls | Guardrails + tracing built in (tracing is OpenAI-platform-centric); no eval harness, no baselines in examples | ~31.5k (Dec 24, 2026 snapshot) | Excellent minimal README. Lineage: successor to **Swarm** (Oct 2024, archived; routines + handoffs). Complaints: model decides handoffs (less deterministic control), still 0.x / fast-moving API, contributions limited to collaborators, best experience is OpenAI-model-centric |
| **LlamaIndex Workflows** (Workflows 1.0, Jun 2025) | Event-driven steps (`@step`, typed events), `AgentWorkflow` for multi-agent handoffs | Serializable `Context` object shared across steps; durable execution newer/less central than LangGraph's | Human-in-the-loop via events (ask/answer), workable but hand-assembled | None built in | (part of LlamaIndex) | Strong for retrieval-heavy apps — the data layer is the best in class. TS packages deprecated upstream; Python is the live line. Less mindshare for pure orchestration |
| **MetaGPT / ChatDev** (research line, 2023) | Simulated software company: fixed role pipeline (PM→architect→engineer→tester), SOPs / chat chains | Pipeline artifacts (PRD, design docs) are the state; no runtime checkpoint/resume | Minimal | Papers report task scores; repos ship no runnable eval harness | MetaGPT ~71k, ChatDev ~35k | Famous READMEs, but MetaGPT's development pace has slowed in 2026 (last push Jan 2026 in Dec snapshots). Demo-shaped, not production-shaped |

## What reviewers praise / complain about (patterns across independent 2026 comparisons)

Praised:
- LangGraph: "the graph you design IS your architecture — nothing hidden"; checkpoint
  replay makes debugging a state-inspection job, not a transcript-reading job.
- CrewAI: fastest time-to-first-demo (hours); non-engineers can read the config.
- OpenAI Agents SDK: few primitives, handoffs are easy to reason about.
- LlamaIndex: retrieval quality out of the box.

Complained about (recurring, multiple sources):
1. **Hidden control flow** (CrewAI implicit delegation, AutoGen group chat): when a run
   misbehaves you cannot point at the edge that fired. Ping-pong delegation loops are
   the #1 cited production failure mode, followed by context blow-up from accumulated
   conversation history and unbounded token/cost burn.
2. **No evals anywhere.** Not one framework or official examples repo ships a golden
   task set, a baseline comparison, or a regression gate. "It worked in the demo" is
   the entire quality story.
3. **Demos need paid API keys and network.** Almost every official example requires an
   OpenAI (or other frontier) key; there is no offline, no-key path to evaluate a repo.
4. **HITL is usually a demo, not a mechanism** — an input() prompt or a user-proxy in a
   chat loop, not a durable interrupt that survives a process restart.
5. **No budgets.** Examples do not cap steps, tokens, or dollars per run; cost is
   discovered on the invoice.
6. **README quality drops after the quickstart**: architecture rationale, failure
   modes, and limitations sections are rare outside LangGraph's own docs.

## Beat-them spec — the gaps THIS repo exploits

Our repo is not a framework. It is one hardened workflow that does the five things the
leaders' examples don't:

1. **Evals with a single-agent baseline (Stage 5).** A golden task set (30–50 tasks)
   and a published headline table: multi-agent vs single-agent — success %, cost/task,
   latency. If multi-agent loses on a metric, the README says so. Nobody in the table
   above publishes this.
2. **Restart-resume proof (Stage 1 test, Stage 2 hardening).** A test kills the run at
   the approval interrupt, builds a NEW graph instance against the same SQLite
   checkpoint file (new process semantics), resumes, and completes. LangGraph makes
   this possible; almost no public repo demonstrates it as a test.
3. **Cost/step budgets as code (Stage 4, stubbed in Stage 1 state).** Max steps, max
   revisions, per-node token accounting in state, enforced by the supervisor — not a
   prompt instruction.
4. **Failure-recovery tests (Stage 4).** Tool error, tool timeout, stuck-loop, and
   malformed-output cases as pytest tests, not anecdotes.
5. **No-key local demo (Stage 1).** A deterministic fake model adapter runs the whole
   workflow offline with zero API keys; real models (Ollama local-first, frontier
   optional) plug into the same adapter interface later. A reviewer can run the repo
   in 3 commands and see a cited synthesis plus the node-visit trace.
6. **Citations verified by a critic, mechanically.** The critic node checks that every
   claim sentence carries a citation and that every citation resolves to retrieved
   evidence — a deterministic check around the LLM, not the LLM grading itself.

## Framework decision

**LangGraph (Python, 1.3.x, MIT), supervisor pattern implemented directly as a graph**
(not the langgraph-supervisor library, which LangChain now steers users away from for
new builds). Reasons: durable checkpointing + interrupts are first-class (our gaps
#2/#4 depend on them), typed state with reducers matches the "hardened" story,
Dec 2026 job postings name this vocabulary, and Python 3.12 on the build machine
satisfies LangGraph 1.3's Python >= 3.11 requirement.

Sources (Dec 2026): langchain-ai/langgraph + langgraph-supervisor-py READMEs;
crewAIInc/crewAI + crewAI-examples READMEs; openai/openai-agents-python README;
Microsoft AutoGen / Microsoft Agent Framework / AG2 status summaries (multiple
Dec 2026 framework comparisons); LlamaIndex Workflows comparisons; FoundationAgents/
MetaGPT and OpenBMB/ChatDev listings; independent comparisons at alicelabs.ai,
agentstashlab.com, dev.to, learnwithparam.com, codehalwell.github.io (Dec 2026).
