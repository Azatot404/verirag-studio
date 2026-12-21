"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BookOpen,
  CheckCircle2,
  Database,
  FlaskConical,
  Languages,
  Play,
  Plus,
  Search,
  Sparkles,
  Trash2,
  XCircle,
} from "lucide-react";
import {
  api,
  DocumentSummary,
  EvalRunSummary,
  HealthStatus,
  ProviderType,
  RAGResponse,
  RetrievalMode,
  RetrievedChunk,
  streamQuery,
  TraceRecord,
} from "@/lib/api";

type Tab = "playground" | "knowledge" | "evals" | "traces";
type Lang = "ru" | "en";

const COPY = {
  ru: {
    subtitle: "Гибридный поиск BM25 + Vector RRF · Локальные/облачные LLM · Авто-оценка Evals",
    connecting: "Подключение к API...",
    docsLabel: "док.",
    chunksLabel: "чанков",
    tabs: {
      playground: "RAG Playground",
      knowledge: "База знаний",
      evals: "Eval Studio",
      traces: "Трейсы",
    },
    modes: {
      hybrid: "Гибридный (BM25 + Dense RRF)",
      dense: "Только векторный (Dense)",
      bm25: "Только лексический (BM25)",
    },
    providers: {
      mock: "Mock-провайдер (оффлайн)",
      ollama: "Ollama (локально)",
      openai: "OpenAI / vLLM",
    },
    askPlaceholder: "Задайте вопрос по базе знаний...",
    askBtn: "Спросить",
    streamingBtn: "Генерация...",
    answerTitle: "Подтверждённый ответ",
    answerPlaceholder: "Задайте вопрос, чтобы получить ответ со ссылками на источники...",
    abstained: "Отказ от ответа (нет данных)",
    confidence: "Уверенность",
    citations: "Источники",
    score: "скор",
    retrievedTitle: "Найденные чанки",
    retrievedEmpty: "Здесь появятся найденные фрагменты документов и их ранги.",
    section: "Раздел",
    indexedDocs: "Проиндексированные документы",
    ingestTitle: "Добавить документ",
    docTitlePh: "Название документа (напр. Регламент деплоя)",
    docSourcePh: "Путь источника (напр. ops/deploy.md)",
    docContentPh: "Вставьте текст или Markdown...",
    ingestBtn: "Загрузить и проиндексировать",
    ingestingBtn: "Чанкинг и индексация...",
    evalHeader: "Golden Set и LLM-as-a-Judge",
    evalDesc: "Оценивает Recall@K, MRR, Faithfulness (1–5), Relevance (1–5) и точность отказа от ответа.",
    runEvalBtn: "Запустить Golden Eval",
    runningEvalBtn: "Идёт оценка...",
    kpis: {
      passRate: "Pass Rate",
      recall: "Средний Recall@K",
      mrr: "Средний MRR",
      faithfulness: "Faithfulness",
      relevance: "Relevance",
      p95: "p95 Задержка",
    },
    evalTable: {
      case: "Кейс",
      status: "Статус",
      recall: "Recall@K",
      mrr: "MRR",
      faithfulness: "Faithfulness",
      relevance: "Relevance",
      reasoning: "Вердикт LLM-Judge",
      pass: "Пройден",
      fail: "Провал",
    },
    tracesTable: {
      id: "Trace ID",
      op: "Операция",
      query: "Запрос",
      provider: "Провайдер / Модель",
      spans: "Спаны",
      total: "Всего (мс)",
      empty: "Трейсов пока нет. Выполните запрос или прогон Eval.",
    },
    samples: [
      "Какие локальные движки инференса и модели одобрены для конфиденциальных данных?",
      "Как устроена синхронизация MES/APS с 1С:ERP и авторизация?",
      "Как VeriRAG объединяет BM25 и векторный поиск?",
      "Какой курс биткоина заложен в бюджет корпоратива на Марсе?",
    ],
  },
  en: {
    subtitle: "Hybrid BM25 + Vector RRF · Local/Cloud LLM · Automated Eval Workbench",
    connecting: "Connecting to API...",
    docsLabel: "docs",
    chunksLabel: "chunks",
    tabs: {
      playground: "RAG Playground",
      knowledge: "Knowledge Base",
      evals: "Eval Studio",
      traces: "Traces",
    },
    modes: {
      hybrid: "Hybrid (BM25 + Dense RRF)",
      dense: "Dense Vector Only",
      bm25: "BM25 Lexical Only",
    },
    providers: {
      mock: "Mock Provider (Offline)",
      ollama: "Ollama (Local)",
      openai: "OpenAI / vLLM",
    },
    askPlaceholder: "Ask a question grounded in your knowledge base...",
    askBtn: "Ask",
    streamingBtn: "Streaming...",
    answerTitle: "Grounded Answer",
    answerPlaceholder: "Run a query to stream a cited response...",
    abstained: "Abstained",
    confidence: "Confidence",
    citations: "Citations",
    score: "score",
    retrievedTitle: "Retrieved Chunks",
    retrievedEmpty: "Retrieved context chunks and ranking scores will appear here.",
    section: "Section",
    indexedDocs: "Indexed Documents",
    ingestTitle: "Ingest New Document",
    docTitlePh: "Document title (e.g., Kubernetes Runbook)",
    docSourcePh: "Source path (e.g., ops/k8s.md)",
    docContentPh: "Paste Markdown or plain text content...",
    ingestBtn: "Ingest & Index",
    ingestingBtn: "Chunking & Embedding...",
    evalHeader: "Golden Set & LLM-as-a-Judge",
    evalDesc: "Evaluates Recall@K, MRR, Faithfulness (1–5), Relevance (1–5), and Abstention Accuracy.",
    runEvalBtn: "Run Golden Eval",
    runningEvalBtn: "Running Eval Suite...",
    kpis: {
      passRate: "Pass Rate",
      recall: "Avg Recall@K",
      mrr: "Avg MRR",
      faithfulness: "Faithfulness",
      relevance: "Relevance",
      p95: "p95 Latency",
    },
    evalTable: {
      case: "Case",
      status: "Status",
      recall: "Recall@K",
      mrr: "MRR",
      faithfulness: "Faithfulness",
      relevance: "Relevance",
      reasoning: "Judge Reasoning",
      pass: "Pass",
      fail: "Fail",
    },
    tracesTable: {
      id: "Trace ID",
      op: "Operation",
      query: "Query",
      provider: "Provider / Model",
      spans: "Spans",
      total: "Total (ms)",
      empty: "No traces recorded yet. Run a query or eval suite.",
    },
    samples: [
      "How does VeriRAG combine BM25 and dense vector search?",
      "Which local inference engines and models are approved for confidential data?",
      "What are the production uptime SLO and p95 latency targets?",
      "What is the exact price of the Enterprise Platinum plan in Mars?",
    ],
  },
} as const;

export default function VeriRAGStudioPage() {
  const [lang, setLang] = useState<Lang>("ru");
  const t = COPY[lang];

  const [activeTab, setActiveTab] = useState<Tab>("playground");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Playground state
  const [query, setQuery] = useState<string>(COPY.ru.samples[0]);
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [provider, setProvider] = useState<ProviderType>("mock");
  const [providerInitialized, setProviderInitialized] = useState(false);
  const [topK, setTopK] = useState(4);
  const [streaming, setStreaming] = useState(false);
  const [streamedAnswer, setStreamedAnswer] = useState("");
  const [retrievedChunks, setRetrievedChunks] = useState<RetrievedChunk[]>([]);
  const [ragResult, setRagResult] = useState<RAGResponse | null>(null);

  // Knowledge Base state
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [newTitle, setNewTitle] = useState("");
  const [newSource, setNewSource] = useState("manual/notes.md");
  const [newContent, setNewContent] = useState("");
  const [ingesting, setIngesting] = useState(false);

  // Eval Studio state
  const [evalRunning, setEvalRunning] = useState(false);
  const [evalRuns, setEvalRuns] = useState<EvalRunSummary[]>([]);

  // Traces state
  const [traces, setTraces] = useState<TraceRecord[]>([]);

  const refreshMetadata = useCallback(async () => {
    try {
      const [h, d, tr, e] = await Promise.all([
        api.health(),
        api.listDocuments(),
        api.getTraces(),
        api.getEvalHistory(),
      ]);
      setHealth(h);
      if (!providerInitialized && (h.provider === "mock" || h.provider === "ollama" || h.provider === "openai")) {
        setProvider(h.provider);
        setProviderInitialized(true);
      }
      setDocs(d);
      setTraces(tr);
      setEvalRuns(e);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to connect to backend API");
    }
  }, []);

  useEffect(() => {
    void refreshMetadata();
  }, [refreshMetadata]);

  const toggleLanguage = () => {
    const next: Lang = lang === "ru" ? "en" : "ru";
    setLang(next);
    setQuery(COPY[next].samples[0]);
  };

  const handleRunQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim() || streaming) return;
    setStreaming(true);
    setStreamedAnswer("");
    setRetrievedChunks([]);
    setRagResult(null);
    setError(null);

    try {
      await streamQuery(
        { query, mode, top_k: topK, provider },
        {
          onRetrieval: (chunks) => setRetrievedChunks(chunks),
          onToken: (token) => setStreamedAnswer((prev) => prev + token),
          onDone: (final) => {
            setRagResult(final);
            setStreamedAnswer(final.answer);
            setRetrievedChunks(final.retrieved_chunks);
          },
        },
      );
      void refreshMetadata();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setStreaming(false);
    }
  };

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim() || !newContent.trim()) return;
    setIngesting(true);
    setError(null);
    try {
      await api.ingestDocument({ title: newTitle, content: newContent, source: newSource });
      setNewTitle("");
      setNewContent("");
      await refreshMetadata();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ingest failed");
    } finally {
      setIngesting(false);
    }
  };

  const handleDeleteDoc = async (docId: string) => {
    try {
      await api.deleteDocument(docId);
      await refreshMetadata();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  };

  const handleRunEvals = async () => {
    setEvalRunning(true);
    setError(null);
    try {
      const summary = await api.runEvals({ mode, top_k: topK, provider });
      setEvalRuns((prev) => [summary, ...prev]);
      await refreshMetadata();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Eval run failed");
    } finally {
      setEvalRunning(false);
    }
  };

  const latestEval = evalRuns[0] ?? null;

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      {/* Top Navbar */}
      <header className="border-b border-zinc-800 bg-zinc-900/60 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600/20 text-indigo-400 ring-1 ring-indigo-500/40">
              <Sparkles className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight">VeriRAG Studio</h1>
              <p className="text-xs text-zinc-400">{t.subtitle}</p>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs">
            {health ? (
              <div className="flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-emerald-300">
                <span className="h-2 w-2 rounded-full bg-emerald-400" />
                <span>
                  {health.documents} {t.docsLabel} · {health.chunks} {t.chunksLabel} · {health.vector_store}
                </span>
              </div>
            ) : (
              <div className="rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-amber-300">
                {t.connecting}
              </div>
            )}

            <button
              onClick={toggleLanguage}
              className="flex items-center gap-1.5 rounded-full border border-zinc-700 bg-zinc-900 px-3 py-1 font-medium text-zinc-200 transition hover:border-indigo-500/60 hover:text-indigo-300"
              title="Switch language / Переключить язык"
            >
              <Languages className="h-3.5 w-3.5" />
              {lang === "ru" ? "RU" : "EN"}
            </button>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="mx-auto flex max-w-7xl gap-1 px-6">
          {(
            [
              { id: "playground", label: t.tabs.playground, icon: Search },
              { id: "knowledge", label: t.tabs.knowledge, icon: Database },
              { id: "evals", label: t.tabs.evals, icon: FlaskConical },
              { id: "traces", label: t.tabs.traces, icon: Activity },
            ] as const
          ).map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setActiveTab(id)}
              className={`flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
                activeTab === id
                  ? "border-indigo-500 text-indigo-300"
                  : "border-transparent text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <Icon className="h-4 w-4" />
              {label}
            </button>
          ))}
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-6">
        {error && (
          <div className="mb-4 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        )}

        {/* TAB 1: RAG PLAYGROUND */}
        {activeTab === "playground" && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="space-y-4 lg:col-span-7">
              <form
                onSubmit={handleRunQuery}
                className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4 space-y-4"
              >
                <div className="flex flex-wrap items-center gap-3">
                  <select
                    value={mode}
                    onChange={(e) => setMode(e.target.value as RetrievalMode)}
                    className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs font-medium text-zinc-200"
                  >
                    <option value="hybrid">{t.modes.hybrid}</option>
                    <option value="dense">{t.modes.dense}</option>
                    <option value="bm25">{t.modes.bm25}</option>
                  </select>

                  <select
                    value={provider}
                    onChange={(e) => setProvider(e.target.value as ProviderType)}
                    className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs font-medium text-zinc-200"
                  >
                    <option value="mock">{t.providers.mock}</option>
                    <option value="ollama">{t.providers.ollama}</option>
                    <option value="openai">{t.providers.openai}</option>
                  </select>

                  <label className="flex items-center gap-2 text-xs text-zinc-400">
                    Top-K: <span className="font-mono text-zinc-200">{topK}</span>
                    <input
                      type="range"
                      min={1}
                      max={10}
                      value={topK}
                      onChange={(e) => setTopK(Number(e.target.value))}
                      className="accent-indigo-500"
                    />
                  </label>
                </div>

                <div className="flex gap-2">
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder={t.askPlaceholder}
                    className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3.5 py-2.5 text-sm text-zinc-100 placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={streaming}
                    className="flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
                  >
                    <Play className="h-4 w-4" />
                    {streaming ? t.streamingBtn : t.askBtn}
                  </button>
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {t.samples.map((sq) => (
                    <button
                      key={sq}
                      type="button"
                      onClick={() => setQuery(sq)}
                      className="rounded-md border border-zinc-800 bg-zinc-950/70 px-2.5 py-1 text-left text-xs text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
                    >
                      {sq}
                    </button>
                  ))}
                </div>
              </form>

              {/* Answer Panel */}
              <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold uppercase tracking-wider text-zinc-400">
                    {t.answerTitle}
                  </h2>
                  {ragResult && (
                    <div className="flex items-center gap-2 text-xs">
                      <span
                        className={`rounded-full px-2.5 py-0.5 font-medium ${
                          ragResult.abstained
                            ? "bg-amber-500/15 text-amber-300"
                            : "bg-emerald-500/15 text-emerald-300"
                        }`}
                      >
                        {ragResult.abstained
                          ? t.abstained
                          : `${t.confidence} ${(ragResult.confidence * 100).toFixed(0)}%`}
                      </span>
                      <span className="font-mono text-zinc-400">{ragResult.latency_ms} ms</span>
                    </div>
                  )}
                </div>

                <div className="min-h-[110px] whitespace-pre-wrap text-sm leading-relaxed text-zinc-100">
                  {streamedAnswer || <span className="text-zinc-500">{t.answerPlaceholder}</span>}
                </div>

                {ragResult && ragResult.citations.length > 0 && (
                  <div className="border-t border-zinc-800 pt-3 space-y-2">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                      {t.citations}
                    </h3>
                    <div className="grid gap-2">
                      {ragResult.citations.map((cit) => (
                        <div
                          key={cit.chunk_id}
                          className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5 text-xs"
                        >
                          <div className="flex items-center justify-between font-medium text-indigo-300">
                            <span>
                              [{cit.index}] {cit.doc_title}
                            </span>
                            <span className="font-mono text-zinc-500">
                              {t.score} {cit.score}
                            </span>
                          </div>
                          <p className="mt-1 text-zinc-400">{cit.snippet}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* Retrieved Chunks Inspector */}
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4 lg:col-span-5 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-zinc-400">
                  <BookOpen className="h-4 w-4 text-indigo-400" />
                  {t.retrievedTitle} ({retrievedChunks.length})
                </h2>
                <span className="text-xs text-zinc-500">RRF / Dense / BM25</span>
              </div>

              <div className="space-y-2.5 max-h-[600px] overflow-y-auto pr-1">
                {retrievedChunks.length === 0 ? (
                  <p className="text-xs text-zinc-500 py-8 text-center">{t.retrievedEmpty}</p>
                ) : (
                  retrievedChunks.map((rc) => (
                    <div
                      key={rc.chunk.chunk_id}
                      className="rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs space-y-1.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-zinc-200">
                          #{rc.rank} · {rc.chunk.doc_title}
                        </span>
                        <span className="rounded bg-indigo-500/15 px-2 py-0.5 font-mono text-indigo-300">
                          {rc.score}
                        </span>
                      </div>
                      {rc.chunk.heading && (
                        <div className="text-[11px] text-zinc-400">
                          {t.section}: {rc.chunk.heading}
                        </div>
                      )}
                      <p className="text-zinc-300 leading-relaxed">{rc.chunk.text}</p>
                      <div className="flex gap-3 pt-1 font-mono text-[11px] text-zinc-500">
                        {rc.dense_score !== null && rc.dense_score !== undefined && (
                          <span>dense: {rc.dense_score}</span>
                        )}
                        {rc.bm25_score !== null && rc.bm25_score !== undefined && (
                          <span>bm25: {rc.bm25_score}</span>
                        )}
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: KNOWLEDGE BASE */}
        {activeTab === "knowledge" && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-5 lg:col-span-7 space-y-4">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-zinc-400">
                {t.indexedDocs} ({docs.length})
              </h2>
              <div className="space-y-2.5">
                {docs.map((d) => (
                  <div
                    key={d.doc_id}
                    className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-950 p-3.5"
                  >
                    <div>
                      <div className="text-sm font-medium text-zinc-100">{d.title}</div>
                      <div className="text-xs text-zinc-400">
                        {d.source} · {d.chunk_count} {t.chunksLabel} · {d.char_count} chars
                      </div>
                    </div>
                    <button
                      onClick={() => handleDeleteDoc(d.doc_id)}
                      className="rounded-lg p-2 text-zinc-400 hover:bg-rose-500/10 hover:text-rose-400"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                ))}
              </div>
            </div>

            <form
              onSubmit={handleIngest}
              className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-5 lg:col-span-5 space-y-3"
            >
              <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-zinc-400">
                <Plus className="h-4 w-4 text-indigo-400" />
                {t.ingestTitle}
              </h2>
              <input
                type="text"
                value={newTitle}
                onChange={(e) => setNewTitle(e.target.value)}
                placeholder={t.docTitlePh}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
                required
              />
              <input
                type="text"
                value={newSource}
                onChange={(e) => setNewSource(e.target.value)}
                placeholder={t.docSourcePh}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
              />
              <textarea
                rows={7}
                value={newContent}
                onChange={(e) => setNewContent(e.target.value)}
                placeholder={t.docContentPh}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100"
                required
              />
              <button
                type="submit"
                disabled={ingesting}
                className="w-full rounded-lg bg-indigo-600 py-2.5 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                {ingesting ? t.ingestingBtn : t.ingestBtn}
              </button>
            </form>
          </div>
        )}

        {/* TAB 3: EVAL STUDIO */}
        {activeTab === "evals" && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-zinc-800 bg-zinc-900/50 p-5">
              <div>
                <h2 className="text-base font-semibold">{t.evalHeader}</h2>
                <p className="text-xs text-zinc-400">{t.evalDesc}</p>
              </div>
              <button
                onClick={handleRunEvals}
                disabled={evalRunning}
                className="flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <FlaskConical className="h-4 w-4" />
                {evalRunning ? t.runningEvalBtn : `${t.runEvalBtn} (${mode})`}
              </button>
            </div>

            {latestEval && (
              <>
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
                  {[
                    { label: t.kpis.passRate, value: `${(latestEval.pass_rate * 100).toFixed(0)}%` },
                    { label: t.kpis.recall, value: latestEval.avg_recall_at_k.toFixed(2) },
                    { label: t.kpis.mrr, value: latestEval.avg_mrr.toFixed(2) },
                    { label: t.kpis.faithfulness, value: `${latestEval.avg_faithfulness}/5` },
                    { label: t.kpis.relevance, value: `${latestEval.avg_relevance}/5` },
                    { label: t.kpis.p95, value: `${latestEval.p95_latency_ms} ms` },
                  ].map((kpi) => (
                    <div
                      key={kpi.label}
                      className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4"
                    >
                      <div className="text-xs text-zinc-400">{kpi.label}</div>
                      <div className="mt-1 text-2xl font-semibold tracking-tight text-zinc-100">
                        {kpi.value}
                      </div>
                    </div>
                  ))}
                </div>

                <div className="overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/50">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-zinc-800 bg-zinc-950/60 text-zinc-400">
                      <tr>
                        <th className="px-4 py-3">{t.evalTable.case}</th>
                        <th className="px-4 py-3">{t.evalTable.status}</th>
                        <th className="px-4 py-3">{t.evalTable.recall}</th>
                        <th className="px-4 py-3">{t.evalTable.mrr}</th>
                        <th className="px-4 py-3">{t.evalTable.faithfulness}</th>
                        <th className="px-4 py-3">{t.evalTable.relevance}</th>
                        <th className="px-4 py-3">{t.evalTable.reasoning}</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-800">
                      {latestEval.results.map((r) => (
                        <tr key={r.case_id} className="hover:bg-zinc-900/80">
                          <td className="px-4 py-3">
                            <div className="font-mono text-zinc-300">{r.case_id}</div>
                            <div className="text-zinc-400 max-w-xs truncate">{r.query}</div>
                          </td>
                          <td className="px-4 py-3">
                            {r.passed ? (
                              <span className="inline-flex items-center gap-1 text-emerald-400">
                                <CheckCircle2 className="h-4 w-4" /> {t.evalTable.pass}
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 text-rose-400">
                                <XCircle className="h-4 w-4" /> {t.evalTable.fail}
                              </span>
                            )}
                          </td>
                          <td className="px-4 py-3 font-mono">{r.recall_at_k}</td>
                          <td className="px-4 py-3 font-mono">{r.mrr}</td>
                          <td className="px-4 py-3 font-mono">{r.faithfulness}</td>
                          <td className="px-4 py-3 font-mono">{r.relevance}</td>
                          <td className="px-4 py-3 text-zinc-400 max-w-md">{r.judge_reasoning}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        )}

        {/* TAB 4: TRACES */}
        {activeTab === "traces" && (
          <div className="overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/50">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-zinc-800 bg-zinc-950/60 text-zinc-400">
                <tr>
                  <th className="px-4 py-3">{t.tracesTable.id}</th>
                  <th className="px-4 py-3">{t.tracesTable.op}</th>
                  <th className="px-4 py-3">{t.tracesTable.query}</th>
                  <th className="px-4 py-3">{t.tracesTable.provider}</th>
                  <th className="px-4 py-3">{t.tracesTable.spans}</th>
                  <th className="px-4 py-3">{t.tracesTable.total}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800">
                {traces.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="px-4 py-8 text-center text-zinc-500">
                      {t.tracesTable.empty}
                    </td>
                  </tr>
                ) : (
                  traces.map((tr) => (
                    <tr key={tr.trace_id} className="hover:bg-zinc-900/80">
                      <td className="px-4 py-3 font-mono text-indigo-300">{tr.trace_id}</td>
                      <td className="px-4 py-3 font-mono">{tr.operation}</td>
                      <td className="px-4 py-3 max-w-xs truncate text-zinc-300">{tr.query}</td>
                      <td className="px-4 py-3 text-zinc-400">
                        {tr.provider} / {tr.model}
                      </td>
                      <td className="px-4 py-3 font-mono text-zinc-400">
                        {tr.spans.map((s) => `${s.name}:${s.duration_ms}ms`).join(" · ")}
                      </td>
                      <td className="px-4 py-3 font-mono text-emerald-300">{tr.total_ms} ms</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        )}
      </main>
    </div>
  );
}
