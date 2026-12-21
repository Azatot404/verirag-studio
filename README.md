# VeriRAG Studio

**Language / Язык:** English | [Русский](README.ru.md)

**Hybrid RAG & LLM Evaluation Workbench** built with **Python (FastAPI, Pydantic v2)**, **Next.js (TypeScript, Tailwind CSS)**, **Qdrant / In-Memory Vector Store**, **Okapi BM25 + Reciprocal Rank Fusion (RRF)**, and **Automated LLM-as-a-Judge Evals**.

Designed for production AI Engineering workflows: closed-loop local inference (**Ollama / vLLM** with Qwen, Llama, DeepSeek), OpenAI-compatible APIs, strict inline citations `[1]`, hallucination abstention, SSE token streaming, span-level tracing, and CI-ready golden-set evaluation gates.

## Architecture

```mermaid
flowchart LR
    UI["Next.js TypeScript UI"] -->|"REST / SSE Stream"| API["FastAPI Backend"]
    API --> Chunker["Heading-Aware Chunker"]
    Chunker --> BM25["Okapi BM25 Index"]
    Chunker --> Vec["Qdrant / In-Memory Vector Store"]
    BM25 --> RRF["Reciprocal Rank Fusion (RRF)"]
    Vec --> RRF
    RRF --> LLM["LLM Provider (Ollama / OpenAI / vLLM / Mock)"]
    LLM -->|"Citations + Abstention"| API
    API --> Eval["Golden Set + LLM-as-a-Judge"]
    API --> Traces["Span Tracer"]
```

## Key Features

- **Hybrid Retrieval (BM25 + Dense + RRF)**: Combines sparse lexical Okapi BM25 with dense cosine similarity via Reciprocal Rank Fusion (`k=60`). Supports `hybrid`, `dense`, and `bm25` modes side-by-side.
- **Heading-Aware Chunking**: Splits Markdown documents along headings first, then recursively at paragraph/sentence boundaries with configurable overlap.
- **Pluggable LLM & Embedding Providers**:
  - `ollama` — local inference (`qwen2.5:7b-instruct`, `llama3`, `deepseek`, `nomic-embed-text`) for closed-loop / confidential data.
  - `openai` — OpenAI, vLLM, or any OpenAI-compatible `/v1` endpoint.
  - `mock` — deterministic offline provider (128-dim feature-hashed embeddings + grounded citation synthesizer) for zero-config demos and CI regression gates.
- **Grounded Generation & SSE Streaming**: Enforces inline `[1]`, `[2]` citations and automatic abstention when context is insufficient.
- **Eval Studio (Golden Sets + LLM-as-a-Judge)**: Measures `Recall@K`, `MRR`, `Faithfulness (1–5)`, `Relevance (1–5)`, `Abstention Accuracy`, and `p95 Latency`.
- **Observability & Tracing**: Records span-level timing (`retrieve`, `llm.generate`, `eval.run`) exposed via `/api/v1/traces`.

## Quickstart

### 1. Run Locally (Zero-Config Offline Mode)

**Backend:**
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) for the Workbench UI, or [http://localhost:8000/docs](http://localhost:8000/docs) for OpenAPI/Swagger.

### 2. Run with Local Ollama or OpenAI

Copy `backend/.env.example` to `backend/.env` and set:
```env
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:7b-instruct
EMBEDDING_MODEL=nomic-embed-text
OLLAMA_BASE_URL=http://localhost:11434
```
Or for Qdrant + full stack via Docker Compose:
```bash
VECTOR_STORE=qdrant docker compose up --build
```

## Testing & Quality Gates

```bash
# Backend unit, integration, SSE, and golden-set eval tests + ruff lint
make test
make lint

# Frontend typecheck & production build
cd frontend && npm run typecheck && npm run build
```

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Service health & index stats |
| `GET` | `/api/v1/documents` | List indexed documents |
| `POST` | `/api/v1/documents` | Ingest & index a document |
| `POST` | `/api/v1/documents/upload` | Upload `.md` / `.txt` file |
| `DELETE` | `/api/v1/documents/{doc_id}` | Remove document from BM25 & vector store |
| `POST` | `/api/v1/query` | Run RAG query with citations & confidence |
| `POST` | `/api/v1/query/stream` | SSE streaming RAG query |
| `POST` | `/api/v1/evals/run` | Execute golden-set evaluation suite |
| `GET` | `/api/v1/traces` | Inspect recent execution traces |

---

## License

This project is licensed under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](./LICENSE)) — noncommercial use, study, and evaluation are permitted. Any commercial use requires prior written permission from the author.
