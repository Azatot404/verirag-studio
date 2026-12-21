from __future__ import annotations

import json
import re
import time
from typing import AsyncIterator, List

from app.core.config import get_settings
from app.core.tracing import TraceBuilder, trace_store
from app.llm.providers import BaseLLMProvider, get_provider
from app.models import Citation, QueryRequest, RAGResponse, RetrievedChunk
from app.rag.retriever import KnowledgeStore

SYSTEM_PROMPT = """You are VeriRAG, a precise enterprise AI assistant.
Answer the user's question ONLY using the numbered context blocks below.
Rules:
1. Cite every factual claim inline using [1], [2], etc. matching the context block number.
2. If the context does not contain enough information to answer the question, reply:
   "I don't have enough information in the knowledge base to answer this question."
3. Be concise, accurate, and never fabricate facts."""

CITATION_RE = re.compile(r"\[(\d+)\]")
ABSTAIN_PHRASES = (
    "don't have enough information",
    "do not have enough information",
    "not enough information",
    "недостаточно информации",
)


def _build_user_prompt(query: str, chunks: List[RetrievedChunk]) -> str:
    context_lines = []
    for i, rc in enumerate(chunks, start=1):
        heading_part = f" | {rc.chunk.heading}" if rc.chunk.heading else ""
        context_lines.append(f"[{i}] ({rc.chunk.doc_title}{heading_part})\n{rc.chunk.text}")
    context_block = "\n\n".join(context_lines) if context_lines else "(No context retrieved)"
    return f"Context:\n{context_block}\n\nQuestion: {query}"


def _extract_citations(answer: str, chunks: List[RetrievedChunk]) -> List[Citation]:
    cited_indices = sorted({int(m) for m in CITATION_RE.findall(answer)})
    citations: List[Citation] = []
    for idx in cited_indices:
        if 1 <= idx <= len(chunks):
            rc = chunks[idx - 1]
            snippet = rc.chunk.text[:180].replace("\n", " ").strip()
            if len(rc.chunk.text) > 180:
                snippet += "..."
            citations.append(
                Citation(
                    index=idx,
                    chunk_id=rc.chunk.chunk_id,
                    doc_title=rc.chunk.doc_title,
                    snippet=snippet,
                    score=rc.score,
                )
            )
    return citations


def _is_abstained(answer: str) -> bool:
    lower = answer.lower()
    return any(p in lower for p in ABSTAIN_PHRASES)


def _compute_confidence(abstained: bool, citations: List[Citation], chunks: List[RetrievedChunk]) -> float:
    if abstained:
        return 0.0
    if not chunks:
        return 0.1
    if citations:
        return round(min(0.98, 0.55 + 0.15 * len(citations)), 2)
    return 0.45


class RAGPipeline:
    """Orchestrates retrieval, grounded generation, citation extraction, and tracing."""

    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store

    async def query(self, req: QueryRequest) -> RAGResponse:
        cfg = get_settings()
        provider: BaseLLMProvider = get_provider(req.provider, req.model, cfg)
        tracer = TraceBuilder(
            operation="rag.query",
            query=req.query,
            provider=provider.name,
            model=provider.model,
        )
        t0 = time.perf_counter()

        with tracer.span("retrieve", mode=req.mode, top_k=str(req.top_k)):
            chunks = await self.store.retrieve(
                query=req.query,
                provider=provider,
                mode=req.mode,
                top_k=req.top_k,
                rrf_k=cfg.rrf_k,
            )

        user_prompt = _build_user_prompt(req.query, chunks)

        with tracer.span("llm.generate", chunks=str(len(chunks))):
            answer = await provider.chat(SYSTEM_PROMPT, user_prompt, json_mode=False)

        abstained = _is_abstained(answer)
        citations = [] if abstained else _extract_citations(answer, chunks)
        confidence = _compute_confidence(abstained, citations, chunks)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        trace_store.add(tracer.finish(status="ok"))

        return RAGResponse(
            trace_id=tracer.trace_id,
            query=req.query,
            mode=req.mode,
            answer=answer,
            citations=citations,
            retrieved_chunks=chunks,
            abstained=abstained,
            confidence=confidence,
            latency_ms=latency_ms,
            provider=provider.name,
            model=provider.model,
        )

    async def query_stream(self, req: QueryRequest) -> AsyncIterator[str]:
        """Yield Server-Sent Events (SSE) for retrieval metadata, tokens, and final payload."""
        cfg = get_settings()
        provider: BaseLLMProvider = get_provider(req.provider, req.model, cfg)
        tracer = TraceBuilder(
            operation="rag.query_stream",
            query=req.query,
            provider=provider.name,
            model=provider.model,
        )
        t0 = time.perf_counter()

        with tracer.span("retrieve", mode=req.mode, top_k=str(req.top_k)):
            chunks = await self.store.retrieve(
                query=req.query,
                provider=provider,
                mode=req.mode,
                top_k=req.top_k,
                rrf_k=cfg.rrf_k,
            )

        yield f"event: retrieval\ndata: {json.dumps([c.model_dump() for c in chunks])}\n\n"

        user_prompt = _build_user_prompt(req.query, chunks)
        full_tokens: List[str] = []

        with tracer.span("llm.stream", chunks=str(len(chunks))):
            async for token in provider.chat_stream(SYSTEM_PROMPT, user_prompt):
                full_tokens.append(token)
                yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"

        answer = "".join(full_tokens).strip()
        abstained = _is_abstained(answer)
        citations = [] if abstained else _extract_citations(answer, chunks)
        confidence = _compute_confidence(abstained, citations, chunks)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        trace_store.add(tracer.finish(status="ok"))

        final_payload = RAGResponse(
            trace_id=tracer.trace_id,
            query=req.query,
            mode=req.mode,
            answer=answer,
            citations=citations,
            retrieved_chunks=chunks,
            abstained=abstained,
            confidence=confidence,
            latency_ms=latency_ms,
            provider=provider.name,
            model=provider.model,
        )
        yield f"event: done\ndata: {final_payload.model_dump_json()}\n\n"
