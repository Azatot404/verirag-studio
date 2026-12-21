from __future__ import annotations

from typing import List

from app.models import DocumentInput

SEED_DOCUMENTS: List[DocumentInput] = [
    DocumentInput(
        title="VeriRAG Architecture & Retrieval Spec",
        source="internal-docs/architecture.md",
        metadata={"category": "architecture", "owner": "ai-platform"},
        content=(
            "# Hybrid Retrieval Pipeline\n"
            "VeriRAG Studio uses a two-stage hybrid retrieval pipeline combining dense semantic "
            "embeddings (stored in Qdrant or in-memory cosine index) with sparse Okapi BM25 "
            "lexical matching. Both ranked lists are merged using Reciprocal Rank Fusion (RRF) "
            "with default smoothing constant k=60.\n\n"
            "# Chunking Strategy\n"
            "Documents are split along Markdown headings first, then recursively chunked at "
            "paragraph and sentence boundaries with 500-character target size and 80-character "
            "overlap to preserve cross-boundary context."
        ),
    ),
    DocumentInput(
        title="Closed-Loop LLM Security Policy",
        source="security/llm-policy.md",
        metadata={"category": "security", "compliance": "internal"},
        content=(
            "# On-Premise Inference Requirement\n"
            "Confidential corporate documents, ERP records, and customer PII must never leave "
            "the company perimeter. All sensitive workloads must run on local inference engines "
            "specifically Ollama or vLLM using approved open-weights models: Qwen 2.5, Llama 3, "
            "or DeepSeek.\n\n"
            "# Prompt Injection & Grounding\n"
            "System prompts enforce strict citation grounding [1], [2] and mandatory abstention "
            "whenever retrieved context does not support a claim."
        ),
    ),
    DocumentInput(
        title="Production SLO & Incident Runbook",
        source="sre/slo-runbook.md",
        metadata={"category": "sre", "tier": "prod"},
        content=(
            "# Service Level Objectives\n"
            "Core API gateways and RAG services maintain a 99.9% monthly uptime SLO. "
            "Hybrid retrieval p95 latency must remain under 150ms, while end-to-end "
            "first-token SSE streaming latency must stay below 800ms.\n\n"
            "# Deployment & Rollback\n"
            "All services run in Docker Compose behind Nginx Reverse Proxy with automated "
            "healthchecks, Gitea webhook auto-deploy, and pre-release pytest eval gates."
        ),
    ),
    DocumentInput(
        title="Auth Core & SSO Integration Guide",
        source="platform/auth-core.md",
        metadata={"category": "platform", "service": "auth-core"},
        content=(
            "# Centralized Authentication\n"
            "Auth Core provides Single Sign-On (SSO) via OpenID Connect (OIDC) across the "
            "MES/APS platform and B2B Partner Portal. Access tokens are issued as RSA-256 "
            "signed JWTs with 15-minute TTL and Redis-backed refresh token rotation."
        ),
    ),
    DocumentInput(
        title="Локальные LLM и контур безопасности (RU)",
        source="security/local-llm-ru.md",
        metadata={"category": "security", "lang": "ru"},
        content=(
            "# Закрытый контур инференса\n"
            "Конфиденциальные документы компании, данные 1С:ERP и персональные данные клиентов "
            "запрещено передавать во внешние облачные API. Для таких задач используются локальные "
            "движки инференса Ollama и vLLM с одобренными open-source моделями Qwen 2.5, Llama 3 и DeepSeek.\n\n"
            "# Контроль галлюцинаций и цитирование\n"
            "Системный промпт требует подтверждать каждый факт ссылкой на источник [1], [2] и "
            "отказываться от ответа (abstention), если в найденных фрагментах недостаточно информации."
        ),
    ),
    DocumentInput(
        title="Архитектура гибридного поиска RAG (RU)",
        source="internal-docs/hybrid-rag-ru.md",
        metadata={"category": "architecture", "lang": "ru"},
        content=(
            "# Двухэтапный гибридный поиск\n"
            "VeriRAG Studio объединяет плотный векторный поиск (Qdrant или in-memory cosine) и "
            "лексический поиск Okapi BM25 с помощью алгоритма Reciprocal Rank Fusion (RRF, k=60). "
            "Это позволяет точно находить как смысловые формулировки, так и точные коды ошибок и артикулы.\n\n"
            "# Стратегия чанкинга\n"
            "Документы сначала разбиваются по заголовкам Markdown, а затем рекурсивно по абзацам "
            "и предложениям с целевым размером 500 символов и перекрытием (overlap) 80 символов."
        ),
    ),
    DocumentInput(
        title="Регламент MES/APS и синхронизация с 1С:ERP (RU)",
        source="platform/mes-erp-ru.md",
        metadata={"category": "platform", "lang": "ru"},
        content=(
            "# Производственное планирование и интеграция\n"
            "Корпоративная система MES/APS включает более 200 REST API эндпоинтов, диаграммы Gantt/Kanban "
            "и обновления в реальном времени через SSE и Socket.IO. Синхронизация заказов с 1С:ERP "
            "выполняется асинхронно через очереди Redis с гарантированной доставкой.\n\n"
            "# Авторизация через Auth Core\n"
            "Единый вход (SSO) для MES/APS и B2B-портала «Личный кабинет Партнёра» реализован на базе "
            "протокола OIDC и токенов JWT с подписью RSA-256."
        ),
    ),
    DocumentInput(
        title="Эксплуатация и SLO продакшена (RU)",
        source="sre/prod-slo-ru.md",
        metadata={"category": "sre", "lang": "ru"},
        content=(
            "# Целевые показатели надёжности\n"
            "Продакшен-инфраструктура на Linux с Docker Compose и Nginx Reverse Proxy (SSL, WebSocket/SSE) "
            "поддерживает аптайм не ниже 99.9%. Задержка p95 для гибридного поиска не превышает 150 мс.\n\n"
            "# Автодеплой и контроль качества\n"
            "Автоматический деплой запускается через Python webhook-сервер для Gitea после прохождения "
            "автотестов и eval-гейта по golden set."
        ),
    ),
]
