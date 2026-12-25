/** Typed client for the workflow API (see src/multiagent_platform/api.py). */

export interface ProviderOption {
  id: string;
  label: string;
  model: string | null;
}

export interface EvidenceItem {
  note_id: string;
  title: string;
  claim: string;
  excerpt: string;
  score: number;
}

export interface Critique {
  passed: boolean;
  issues: string[];
  checked_claims: number;
}

export interface ApprovalPayload {
  question: string;
  draft: string;
  citations: string[];
  critique: Critique | null;
}

export interface RunSnapshot {
  run_id: string;
  provider: string;
  status: string;
  question: string;
  plan: string[];
  evidence: EvidenceItem[];
  draft: string;
  citations: string[];
  critique: Critique | null;
  final: string;
  trace: string[];
  tokens_used: number;
  steps_used: number;
  terminal_reason: string;
  events: Array<Record<string, unknown>>;
  approval: ApprovalPayload | null;
  error: string | null;
}

export interface StreamEvent {
  type: "node" | "status" | "end";
  node?: string;
  trace?: string[];
  tokens_used?: number;
  events?: Array<Record<string, unknown>>;
  status?: string;
  error?: string;
}

async function jsonOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw new Error(`API ${response.status}: ${await response.text()}`);
  }
  return (await response.json()) as T;
}

export async function fetchProviders(): Promise<ProviderOption[]> {
  const data = await jsonOrThrow<{ providers: ProviderOption[] }>(
    await fetch("/api/config"),
  );
  return data.providers;
}

export async function startRun(
  question: string,
  provider: string,
): Promise<{ run_id: string; status: string }> {
  return jsonOrThrow(
    await fetch("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, provider }),
    }),
  );
}

export async function fetchRun(runId: string): Promise<RunSnapshot> {
  return jsonOrThrow(await fetch(`/api/runs/${runId}`));
}

export async function sendDecision(
  runId: string,
  approved: boolean,
): Promise<{ run_id: string; status: string }> {
  return jsonOrThrow(
    await fetch(`/api/runs/${runId}/decision`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ approved }),
    }),
  );
}

/** Subscribe to a run's SSE stream; returns an unsubscribe function. */
export function subscribeToRun(
  runId: string,
  onEvent: (event: StreamEvent) => void,
  onClose: () => void,
): () => void {
  const source = new EventSource(`/api/runs/${runId}/events`);
  source.onmessage = (message) => {
    const event = JSON.parse(message.data as string) as StreamEvent;
    onEvent(event);
    if (event.type === "end") {
      source.close();
      onClose();
    }
  };
  source.onerror = () => {
    source.close();
    onClose();
  };
  return () => source.close();
}
