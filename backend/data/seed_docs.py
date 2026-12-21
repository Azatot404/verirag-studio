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
]
