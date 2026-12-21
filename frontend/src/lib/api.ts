export type RetrievalMode = "hybrid" | "dense" | "bm25";
export type ProviderType = "mock" | "ollama" | "openai";

export interface HealthStatus {
  status: string;
  app: string;
  version: string;
  provider: string;
  vector_store: string;
  documents: number;
  chunks: number;
}

export interface DocumentSummary {
  doc_id: string;
  title: string;
  source: string;
  chunk_count: number;
  char_count: number;
}

export interface Chunk {
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  source: string;
  index: number;
  text: string;
  heading?: string | null;
}

export interface RetrievedChunk {
  chunk: Chunk;
  score: number;
  dense_score?: number | null;
  bm25_score?: number | null;
  rank: number;
}

export interface Citation {
  index: number;
  chunk_id: string;
  doc_title: string;
  snippet: string;
  score: number;
}

export interface RAGResponse {
  trace_id: string;
  query: string;
  mode: RetrievalMode;
  answer: string;
  citations: Citation[];
  retrieved_chunks: RetrievedChunk[];
  abstained: boolean;
  confidence: number;
  latency_ms: number;
  provider: string;
  model: string;
}

export interface EvalCaseResult {
  case_id: string;
  query: string;
  passed: boolean;
  recall_at_k: number;
  mrr: number;
  faithfulness: number;
  relevance: number;
  abstained: boolean;
  should_abstain: boolean;
  latency_ms: number;
  judge_reasoning: string;
  answer_preview: string;
}

export interface EvalRunSummary {
  run_id: string;
  mode: RetrievalMode;
  top_k: number;
  provider: string;
  model: string;
  total_cases: number;
  passed_cases: number;
  pass_rate: number;
  avg_recall_at_k: number;
  avg_mrr: number;
  avg_faithfulness: number;
  avg_relevance: number;
  p95_latency_ms: number;
  results: EvalCaseResult[];
}

export interface TraceRecord {
  trace_id: string;
  operation: string;
  query: string;
  provider: string;
  model: string;
  total_ms: number;
  status: string;
  spans: { name: string; duration_ms: number; metadata: Record<string, string> }[];
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000/api/v1";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`API ${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<HealthStatus>("/health"),
  listDocuments: () => request<DocumentSummary[]>("/documents"),
  ingestDocument: (payload: { title: string; content: string; source: string }) =>
    request<{ doc_id: string; title: string; chunks_created: number }>("/documents", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteDocument: (docId: string) =>
    request<{ deleted: boolean }>(`/documents/${docId}`, { method: "DELETE" }),
  query: (payload: { query: string; mode: RetrievalMode; top_k: number; provider?: ProviderType }) =>
    request<RAGResponse>("/query", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runEvals: (payload: { mode: RetrievalMode; top_k: number; provider?: ProviderType }) =>
    request<EvalRunSummary>("/evals/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getEvalHistory: () => request<EvalRunSummary[]>("/evals/history"),
  getTraces: () => request<TraceRecord[]>("/traces"),
};

export async function streamQuery(
  payload: { query: string; mode: RetrievalMode; top_k: number; provider?: ProviderType },
  callbacks: {
    onRetrieval: (chunks: RetrievedChunk[]) => void;
    onToken: (token: string) => void;
    onDone: (final: RAGResponse) => void;
  },
): Promise<void> {
  const res = await fetch(`${API_BASE}/query/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok || !res.body) {
    throw new Error(`Stream error: ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split("\n\n");
    buffer = events.pop() ?? "";

    for (const rawEvent of events) {
      const lines = rawEvent.split("\n");
      let eventName = "";
      let dataStr = "";
      for (const line of lines) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (!dataStr) continue;
      if (eventName === "retrieval") {
        callbacks.onRetrieval(JSON.parse(dataStr) as RetrievedChunk[]);
      } else if (eventName === "token") {
        const parsed = JSON.parse(dataStr) as { token: string };
        callbacks.onToken(parsed.token);
      } else if (eventName === "done") {
        callbacks.onDone(JSON.parse(dataStr) as RAGResponse);
      }
    }
  }
}
