from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from app.core.config import get_settings
from app.llm.providers import BaseLLMProvider
from app.models import Chunk, DocumentInput, DocumentSummary, RetrievalMode, RetrievedChunk
from app.rag.bm25 import BM25Index
from app.rag.chunker import chunk_document
from app.rag.vector_store import BaseVectorStore, InMemoryVectorStore, QdrantVectorStore


def reciprocal_rank_fusion(
    dense_hits: List[Tuple[str, float]],
    bm25_hits: List[Tuple[str, float]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> List[Tuple[str, float, Optional[float], Optional[float]]]:
    """
    Combine dense and lexical rankings using Reciprocal Rank Fusion (RRF).
    Returns list of (chunk_id, rrf_score, dense_score, bm25_score).
    """
    scores: Dict[str, float] = {}
    dense_map: Dict[str, float] = {}
    bm25_map: Dict[str, float] = {}

    for rank, (cid, score) in enumerate(dense_hits, start=1):
        dense_map[cid] = score
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    for rank, (cid, score) in enumerate(bm25_hits, start=1):
        bm25_map[cid] = score
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        (cid, rrf_score, dense_map.get(cid), bm25_map.get(cid))
        for cid, rrf_score in ranked
    ]


class KnowledgeStore:
    """Manages indexed documents, chunks, BM25 index, and dense vector store."""

    def __init__(self, vector_store: Optional[BaseVectorStore] = None) -> None:
        cfg = get_settings()
        if vector_store is not None:
            self.vector_store = vector_store
        elif cfg.vector_store == "qdrant":
            self.vector_store = QdrantVectorStore(cfg.qdrant_url, cfg.qdrant_collection)
        else:
            self.vector_store = InMemoryVectorStore()

        self.bm25 = BM25Index()
        self._chunks: Dict[str, Chunk] = {}
        self._docs: Dict[str, DocumentSummary] = {}

    def _rebuild_bm25(self) -> None:
        self.bm25.rebuild([(cid, chunk.text) for cid, chunk in self._chunks.items()])

    async def ingest(
        self,
        doc: DocumentInput,
        provider: BaseLLMProvider,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ) -> Tuple[str, int]:
        doc_id, chunks = chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        # Replace existing chunks for same doc_id if re-ingesting
        await self.delete_document(doc_id)

        if chunks:
            embeddings = await provider.embed([c.text for c in chunks])
            await self.vector_store.upsert(chunks, embeddings)
            for chunk in chunks:
                self._chunks[chunk.chunk_id] = chunk
            self._rebuild_bm25()

        self._docs[doc_id] = DocumentSummary(
            doc_id=doc_id,
            title=doc.title,
            source=doc.source,
            chunk_count=len(chunks),
            char_count=len(doc.content),
        )
        return doc_id, len(chunks)

    async def delete_document(self, doc_id: str) -> bool:
        existed = doc_id in self._docs
        self._docs.pop(doc_id, None)
        to_remove = [cid for cid, c in self._chunks.items() if c.doc_id == doc_id]
        for cid in to_remove:
            self._chunks.pop(cid, None)
        await self.vector_store.delete_by_doc_id(doc_id)
        if to_remove:
            self._rebuild_bm25()
        return existed

    def list_documents(self) -> List[DocumentSummary]:
        return list(self._docs.values())

    def get_chunks(self, doc_id: Optional[str] = None) -> List[Chunk]:
        if doc_id:
            return [c for c in self._chunks.values() if c.doc_id == doc_id]
        return list(self._chunks.values())

    async def retrieve(
        self,
        query: str,
        provider: BaseLLMProvider,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> List[RetrievedChunk]:
        if not self._chunks:
            return []

        candidate_k = max(top_k * 3, 15)
        dense_hits: List[Tuple[str, float]] = []
        bm25_hits: List[Tuple[str, float]] = []

        if mode in ("hybrid", "dense"):
            q_emb = (await provider.embed([query]))[0]
            dense_hits = await self.vector_store.search(q_emb, top_k=candidate_k)

        if mode in ("hybrid", "bm25"):
            bm25_hits = self.bm25.score(query, top_k=candidate_k)

        results: List[RetrievedChunk] = []
        if mode == "dense":
            for rank, (cid, score) in enumerate(dense_hits[:top_k], start=1):
                if cid in self._chunks:
                    results.append(
                        RetrievedChunk(
                            chunk=self._chunks[cid],
                            score=round(score, 4),
                            dense_score=round(score, 4),
                            rank=rank,
                        )
                    )
        elif mode == "bm25":
            for rank, (cid, score) in enumerate(bm25_hits[:top_k], start=1):
                if cid in self._chunks:
                    results.append(
                        RetrievedChunk(
                            chunk=self._chunks[cid],
                            score=round(score, 4),
                            bm25_score=round(score, 4),
                            rank=rank,
                        )
                    )
        else:
            fused = reciprocal_rank_fusion(dense_hits, bm25_hits, rrf_k=rrf_k, top_k=top_k)
            for rank, (cid, rrf_score, d_score, b_score) in enumerate(fused, start=1):
                if cid in self._chunks:
                    results.append(
                        RetrievedChunk(
                            chunk=self._chunks[cid],
                            score=round(rrf_score, 4),
                            dense_score=round(d_score, 4) if d_score is not None else None,
                            bm25_score=round(b_score, 4) if b_score is not None else None,
                            rank=rank,
                        )
                    )
        return results

    async def clear(self) -> None:
        self._chunks.clear()
        self._docs.clear()
        self.bm25.rebuild([])
        await self.vector_store.clear()
