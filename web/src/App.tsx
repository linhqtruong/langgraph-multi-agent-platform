import { useCallback, useEffect, useRef, useState } from "react";

import type {
  ApprovalPayload,
  EvidenceItem,
  ProviderOption,
  RunSnapshot,
} from "./api";
import { fetchProviders, fetchRun, sendDecision, startRun, subscribeToRun } from "./api";

const PIPELINE = [
  { id: "supervisor", label: "Supervisor", detail: "Plans and routes the run" },
  { id: "researcher", label: "Researcher", detail: "Retrieves evidence via MCP tools" },
  { id: "analyst", label: "Analyst", detail: "Drafts the cited synthesis" },
  { id: "critic", label: "Critic", detail: "Mechanically verifies every citation" },
  { id: "approval", label: "Approval", detail: "Human gate — nothing publishes without it" },
] as const;

const DEFAULT_QUESTION = "How do honey bees survive the winter?";

/** Render draft/final text with [note-id] citations shown as chips. */
function CitedText({ text }: { text: string }) {
  const parts = text.split(/(\[[a-z0-9-]+\])/g);
  return (
    <p className="cited-text">
      {parts.map((part, index) =>
        /^\[[a-z0-9-]+\]$/.test(part) ? (
          <span key={index} className="citation-chip">
            {part.slice(1, -1)}
          </span>
        ) : (
          <span key={index}>{part}</span>
        ),
      )}
    </p>
  );
}

function EvidenceList({ evidence, citedIds }: { evidence: EvidenceItem[]; citedIds: string[] }) {
  if (evidence.length === 0) return null;
  return (
    <div className="evidence-list">
      <h3>Retrieved evidence</h3>
      {evidence.map((item) => (
        <article
          key={item.note_id}
          className={citedIds.includes(item.note_id) ? "evidence cited" : "evidence"}
        >
          <header>
            <span className="evidence-id">{item.note_id}</span>
            <span className="evidence-title">{item.title}</span>
            {citedIds.includes(item.note_id) && <span className="cited-tag">cited</span>}
          </header>
          <p>{item.excerpt}</p>
        </article>
      ))}
    </div>
  );
}

function CritiqueBadge({ approval }: { approval: ApprovalPayload }) {
  const critique = approval.critique;
  if (!critique) return null;
  return (
    <div className={critique.passed ? "critique passed" : "critique failed"}>
      <strong>{critique.passed ? "Critic: passed" : "Critic: failed"}</strong>
      <span>
        {critique.checked_claims} claim{critique.checked_claims === 1 ? "" : "s"} checked
        {critique.issues.length > 0 ? ` — ${critique.issues.join("; ")}` : ""}
      </span>
    </div>
  );
}

export default function App() {
  const [providers, setProviders] = useState<ProviderOption[]>([]);
  const [provider, setProvider] = useState("fake");
  const [question, setQuestion] = useState(DEFAULT_QUESTION);
  const [runId, setRunId] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<RunSnapshot | null>(null);
  const [liveTrace, setLiveTrace] = useState<string[]>([]);
  const [liveTokens, setLiveTokens] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const unsubscribeRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    fetchProviders()
      .then(setProviders)
      .catch(() => setError("Could not load provider configuration from the API."));
    // Deep link: ?run=<id> reattaches to an existing run (e.g. one started
    // from the CLI or a previous session) and shows its current state.
    const linked = new URLSearchParams(window.location.search).get("run");
    if (linked) {
      setRunId(linked);
      fetchRun(linked)
        .then((snap) => {
          setSnapshot(snap);
          if (snap.status === "running") {
            setBusy(true);
            watch(linked);
          }
        })
        .catch(() => setError("The linked run could not be loaded."));
    }
    return () => unsubscribeRef.current?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const refresh = useCallback(async (id: string) => {
    try {
      setSnapshot(await fetchRun(id));
    } catch {
      setError("Could not load the run state.");
    }
  }, []);

  const watch = useCallback(
    (id: string) => {
      unsubscribeRef.current?.();
      unsubscribeRef.current = subscribeToRun(
        id,
        (event) => {
          if (event.type === "node") {
            if (event.trace && event.trace.length > 0) {
              setLiveTrace((prev) => [...prev, ...(event.trace ?? [])]);
            }
            if (typeof event.tokens_used === "number" && event.tokens_used > 0) {
              setLiveTokens((prev) => prev + (event.tokens_used ?? 0));
            }
          }
        },
        () => {
          void refresh(id);
          setBusy(false);
        },
      );
    },
    [refresh],
  );

  const onStart = async () => {
    setError(null);
    setSnapshot(null);
    setLiveTrace([]);
    setLiveTokens(0);
    setBusy(true);
    try {
      const started = await startRun(question.trim(), provider);
      setRunId(started.run_id);
      watch(started.run_id);
    } catch {
      setError("The run could not be started. Is the API server running?");
      setBusy(false);
    }
  };

  const onDecision = async (approved: boolean) => {
    if (!runId) return;
    setBusy(true);
    setError(null);
    try {
      await sendDecision(runId, approved);
      watch(runId);
    } catch {
      setError("The decision could not be delivered to the approval gate.");
      setBusy(false);
    }
  };

  const status = snapshot?.status ?? (busy ? "running" : "idle");
  const trace = snapshot && snapshot.trace.length > 0 ? snapshot.trace : liveTrace;
  const tokens = snapshot ? snapshot.tokens_used : liveTokens;
  const approval = snapshot?.approval ?? null;
  const visitedNodes = new Set(trace.map((entry) => entry.split(":")[0].trim()));

  return (
    <div className="page">
      <header className="topbar">
        <div>
          <h1>Multi-Agent Platform</h1>
          <p className="tagline">
            Research → critique → cited synthesis, with a human approval gate.
          </p>
        </div>
        <div className="status-pill" data-status={status}>
          {status.replaceAll("_", " ")}
        </div>
      </header>

      <main className="layout">
        <aside className="sidebar">
          <section className="card">
            <h2>New run</h2>
            <label htmlFor="question">Research question</label>
            <textarea
              id="question"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              rows={3}
              disabled={busy}
            />
            <label htmlFor="provider">Model provider</label>
            <select
              id="provider"
              value={provider}
              onChange={(event) => setProvider(event.target.value)}
              disabled={busy}
            >
              {providers.map((option) => (
                <option key={option.id} value={option.id}>
                  {option.label}
                  {option.model ? ` — ${option.model}` : ""}
                </option>
              ))}
            </select>
            <button
              className="primary"
              onClick={() => void onStart()}
              disabled={busy || question.trim().length === 0}
            >
              {busy ? "Running…" : "Start run"}
            </button>
            {error && <p className="error">{error}</p>}
          </section>

          <section className="card">
            <h2>Pipeline</h2>
            <ol className="pipeline">
              {PIPELINE.map((node) => {
                const visited = visitedNodes.has(node.id);
                const isGate = node.id === "approval" && status === "awaiting_approval";
                return (
                  <li key={node.id} className={visited ? "done" : isGate ? "active" : ""}>
                    <span className="dot" />
                    <div>
                      <strong>{node.label}</strong>
                      <small>{node.detail}</small>
                    </div>
                  </li>
                );
              })}
            </ol>
            <div className="run-meta">
              <span>Tokens used: {tokens}</span>
              {snapshot && <span>Steps: {snapshot.steps_used}</span>}
              {runId && <span>Run {runId}</span>}
            </div>
            {trace.length > 0 && (
              <details className="trace-details">
                <summary>Node trace ({trace.length})</summary>
                <ul>
                  {trace.map((entry, index) => (
                    <li key={index}>{entry}</li>
                  ))}
                </ul>
              </details>
            )}
          </section>
        </aside>

        <section className="main-panel">
          {status === "idle" && (
            <div className="card empty">
              <h2>No run yet</h2>
              <p>
                Start a run and watch each agent work. When the critic has verified the
                draft, the run pauses here for your decision — the synthesis is only
                published if you approve it.
              </p>
            </div>
          )}

          {status === "running" && (
            <div className="card empty">
              <h2>Agents at work…</h2>
              <p>
                The supervisor routes each step; the researcher retrieves evidence
                through its MCP tool allowlist; the analyst drafts; the critic checks
                every citation mechanically.
              </p>
            </div>
          )}

          {status === "awaiting_approval" && approval && snapshot && (
            <div className="card approval">
              <div className="approval-head">
                <h2>Approval required</h2>
                <CritiqueBadge approval={approval} />
              </div>
              <p className="approval-question">{approval.question}</p>
              <CitedText text={approval.draft} />
              <EvidenceList evidence={snapshot.evidence} citedIds={approval.citations} />
              <div className="decision-row">
                <div>
                  <button className="approve" onClick={() => void onDecision(true)} disabled={busy}>
                    Approve and publish
                  </button>
                  <button className="reject" onClick={() => void onDecision(false)} disabled={busy}>
                    Reject
                  </button>
                </div>
                <p className="decision-note">
                  Approving makes this synthesis the run's final output. Rejecting ends
                  the run and publishes nothing.
                </p>
              </div>
            </div>
          )}

          {status === "approved" && snapshot && (
            <div className="card result">
              <h2>Final synthesis — approved</h2>
              <p className="approval-question">{snapshot.question}</p>
              <CitedText text={snapshot.final} />
              <EvidenceList evidence={snapshot.evidence} citedIds={snapshot.citations} />
            </div>
          )}

          {status === "rejected" && (
            <div className="card empty rejected">
              <h2>Rejected — nothing published</h2>
              <p>
                The human reviewer rejected the draft at the approval gate. The run
                ended with no final output, exactly as the workflow contract requires.
              </p>
            </div>
          )}

          {(status === "error" ||
            status === "failed_critique" ||
            status === "budget_exceeded" ||
            status === "loop_detected") && (
            <div className="card empty rejected">
              <h2>
                {status === "error" && "Run failed"}
                {status === "failed_critique" && "Run failed the critique"}
                {status === "budget_exceeded" && "Run stopped — budget exceeded"}
                {status === "loop_detected" && "Run stopped — loop detected"}
              </h2>
              <p>
                {snapshot?.error ??
                  snapshot?.terminal_reason ??
                  "The run ended without a publishable draft."}
              </p>
            </div>
          )}
        </section>
      </main>

      <footer className="footer">
        <span>
          LangGraph workflow with durable checkpointing, an MCP tool layer, mechanically
          verified citations, and a human approval interrupt.
        </span>
      </footer>
    </div>
  );
}
