# VeriRAG Studio

**Язык / Language:** [English](README.md) | Русский

**Платформа гибридного RAG-поиска и автоматической оценки LLM (Eval Workbench)** на базе **Python (FastAPI, Pydantic v2)**, **Next.js (TypeScript, Tailwind CSS)**, **Qdrant / In-Memory Vector Store**, **Okapi BM25 + Reciprocal Rank Fusion (RRF)** и **LLM-as-a-Judge**.

Проект ориентирован на продакшен-сценарии AI-разработки: локальный инференс в закрытом контуре (**Ollama / vLLM** с моделями Qwen, Llama, DeepSeek), OpenAI-совместимые API, строгое цитирование источников `[1]`, отказ от ответа (abstention) при нехватке данных, SSE-стриминг токенов, трассировка спанов и CI-гейт по golden set.

## Архитектура

```mermaid
flowchart LR
    UI["Next.js TypeScript UI (RU / EN)"] -->|"REST / SSE Стрим"| API["FastAPI Backend"]
    API --> Chunker["Чанкер по заголовкам"]
    Chunker --> BM25["Индекс Okapi BM25"]
    Chunker --> Vec["Qdrant / In-Memory Vector Store"]
    BM25 --> RRF["Reciprocal Rank Fusion (RRF)"]
    Vec --> RRF
    RRF --> LLM["LLM-провайдер (Ollama / OpenAI / vLLM / Mock)"]
    LLM -->|"Цитаты + Abstention"| API
    API --> Eval["Golden Set + LLM-as-a-Judge"]
    API --> Traces["Трейсер спанов"]
```

## Ключевые возможности

- **Гибридный поиск (BM25 + Dense + RRF)**: объединяет лексический Okapi BM25 и плотный векторный поиск через Reciprocal Rank Fusion (`k=60`). Поддерживает переключение режимов `hybrid`, `dense` и `bm25`.
- **Чанкинг с учётом структуры Markdown**: сначала режет документ по заголовкам, затем рекурсивно по абзацам и предложениям с настраиваемым перекрытием (overlap).
- **Подключаемые LLM и эмбеддинги**:
  - `ollama` — локальный инференс (`qwen2.5:7b-instruct`, `llama3`, `deepseek`, `nomic-embed-text`) для работы с конфиденциальными данными в закрытом контуре.
  - `openai` — OpenAI, vLLM или любой OpenAI-совместимый `/v1` эндпоинт.
  - `mock` — детерминированный оффлайн-провайдер (128-мерные feature-hashed эмбеддинги + синтез ответов с цитатами) для быстрого демо и CI без API-ключей.
- **Контроль галлюцинаций и SSE-стриминг**: промпт требует inline-цитат `[1]`, `[2]` и честного отказа от ответа, если в найденных фрагментах недостаточно фактов.
- **Eval Studio (Golden Set + LLM-as-a-Judge)**: считает `Recall@K`, `MRR`, `Faithfulness (1–5)`, `Relevance (1–5)`, `Abstention Accuracy` и `p95 Latency` на русском и английском наборах кейсов.
- **Наблюдаемость (Tracing)**: сохраняет спаны выполнения (`retrieve`, `llm.generate`, `eval.run`) с точным временем в мс (`/api/v1/traces`).

## Быстрый старт

### 1. Локальный запуск (оффлайн-режим без ключей)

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

Открой [http://localhost:3000](http://localhost:3000) (UI поддерживает переключение `RU / EN` в шапке) или [http://localhost:8000/docs](http://localhost:8000/docs) для Swagger/OpenAPI.

### 2. Запуск с локальной Ollama или OpenAI

Скопируй `backend/.env.example` в `backend/.env` и укажи:
```env
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:7b-instruct
EMBEDDING_MODEL=nomic-embed-text
OLLAMA_BASE_URL=http://localhost:11434
```
Либо подними весь стек вместе с **Qdrant** через Docker Compose:
```bash
VECTOR_STORE=qdrant docker compose up --build
```

## Тесты и контроль качества

```bash
# Юнит-тесты, интеграционные тесты, SSE и golden-set eval gate + ruff
make test
make lint

# Проверка типов и production-сборка фронтенда
cd frontend && npm run typecheck && npm run build
```

## Основные API-эндпоинты

| Метод | Эндпоинт | Назначение |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Состояние сервиса и статистика индекса |
| `GET` | `/api/v1/documents` | Список проиндексированных документов |
| `POST` | `/api/v1/documents` | Загрузка и индексация документа |
| `POST` | `/api/v1/documents/upload` | Загрузка `.md` / `.txt` файла |
| `DELETE` | `/api/v1/documents/{doc_id}` | Удаление документа из BM25 и векторного индекса |
| `POST` | `/api/v1/query` | RAG-запрос с цитатами и оценкой уверенности |
| `POST` | `/api/v1/query/stream` | SSE-стриминг ответа и найденных чанков |
| `POST` | `/api/v1/evals/run` | Прогон оценки по golden set |
| `GET` | `/api/v1/traces` | Просмотр истории трейсов |

---

## Лицензия

Проект распространяется под лицензией **PolyForm Noncommercial License 1.0.0** ([LICENSE](./LICENSE)) — разрешено некоммерческое использование, изучение и запуск в ознакомительных целях. Любое коммерческое использование запрещено без письменного разрешения автора.
