from __future__ import annotations

import pytest

from app.llm.providers import DeterministicMockProvider
from app.models import DocumentInput
from app.rag.retriever import KnowledgeStore, reciprocal_rank_fusion


def test_reciprocal_rank_fusion_merges_rankings() -> None:
    dense = [("c1", 0.9), ("c2", 0.8), ("c3", 0.7)]
    bm25 = [("c2", 12.0), ("c4", 9.0), ("c1", 5.0)]
    fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60, top_k=3)
    top_ids = [item[0] for item in fused]
    # c2 is rank 2 in dense and rank 1 in bm25 -> highest or tied with c1
    assert set(top_ids[:2]) == {"c1", "c2"}
    assert fused[0][2] is not None and fused[0][3] is not None


@pytest.mark.asyncio
async def test_knowledge_store_hybrid_retrieve_and_delete() -> None:
    store = KnowledgeStore()
    provider = DeterministicMockProvider()

    doc_id_1, _ = await store.ingest(
        DocumentInput(
            title="Ollama Guide",
            content="Ollama runs local Qwen 2.5 and Llama 3 models inside an isolated perimeter.",
        ),
        provider=provider,
    )
    await store.ingest(
        DocumentInput(
            title="Frontend Guide",
            content="Next.js App Router renders React Server Components with Tailwind CSS.",
        ),
        provider=provider,
    )

    hits = await store.retrieve("local Qwen Ollama perimeter", provider=provider, mode="hybrid", top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk.doc_title == "Ollama Guide"

    deleted = await store.delete_document(doc_id_1)
    assert deleted is True
    remaining_docs = store.list_documents()
    assert len(remaining_docs) == 1
    assert remaining_docs[0].title == "Frontend Guide"
