from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import httpx
import numpy as np

from app.models import Chunk


class BaseVectorStore(ABC):
    """Abstract dense vector store for chunk embeddings."""

    @abstractmethod
    async def upsert(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        pass

    @abstractmethod
    async def search(self, query_embedding: List[float], top_k: int = 10) -> List[Tuple[str, float]]:
        pass

    @abstractmethod
    async def delete_by_doc_id(self, doc_id: str) -> None:
        pass

    @abstractmethod
    async def clear(self) -> None:
        pass


class InMemoryVectorStore(BaseVectorStore):
    """NumPy-backed cosine similarity store for zero-config local & CI execution."""

    def __init__(self) -> None:
        self._vectors: Dict[str, np.ndarray] = {}
        self._doc_map: Dict[str, str] = {}

    async def upsert(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        for chunk, emb in zip(chunks, embeddings):
            arr = np.asarray(emb, dtype=np.float32)
            norm = float(np.linalg.norm(arr)) or 1.0
            self._vectors[chunk.chunk_id] = arr / norm
            self._doc_map[chunk.chunk_id] = chunk.doc_id

    async def search(self, query_embedding: List[float], top_k: int = 10) -> List[Tuple[str, float]]:
        if not self._vectors:
            return []
        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q)) or 1.0
        q = q / q_norm

        ids = list(self._vectors.keys())
        mat = np.stack([self._vectors[cid] for cid in ids])
        sims = mat @ q
        top_indices = np.argsort(-sims)[:top_k]
        return [(ids[int(i)], float(sims[int(i)])) for i in top_indices]

    async def delete_by_doc_id(self, doc_id: str) -> None:
        to_remove = [cid for cid, did in self._doc_map.items() if did == doc_id]
        for cid in to_remove:
            self._vectors.pop(cid, None)
            self._doc_map.pop(cid, None)

    async def clear(self) -> None:
        self._vectors.clear()
        self._doc_map.clear()


class QdrantVectorStore(BaseVectorStore):
    """Async Qdrant REST API vector store."""

    def __init__(self, url: str, collection: str) -> None:
        self.url = url.rstrip("/")
        self.collection = collection
        self._initialized = False

    async def _ensure_collection(self, dim: int) -> None:
        if self._initialized:
            return
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(f"{self.url}/collections/{self.collection}")
            if resp.status_code == 404:
                create_resp = await client.put(
                    f"{self.url}/collections/{self.collection}",
                    json={"vectors": {"size": dim, "distance": "Cosine"}},
                )
                create_resp.raise_for_status()
        self._initialized = True

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))

    async def upsert(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        if not chunks:
            return
        await self._ensure_collection(len(embeddings[0]))
        points = [
            {
                "id": self._point_id(chunk.chunk_id),
                "vector": emb,
                "payload": {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "doc_title": chunk.doc_title,
                },
            }
            for chunk, emb in zip(chunks, embeddings)
        ]
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.put(
                f"{self.url}/collections/{self.collection}/points?wait=true",
                json={"points": points},
            )
            resp.raise_for_status()

    async def search(self, query_embedding: List[float], top_k: int = 10) -> List[Tuple[str, float]]:
        if not self._initialized:
            return []
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{self.url}/collections/{self.collection}/points/search",
                json={"vector": query_embedding, "limit": top_k, "with_payload": True},
            )
            resp.raise_for_status()
            results = resp.json().get("result", [])
            return [
                (r["payload"]["chunk_id"], float(r["score"]))
                for r in results
                if "payload" in r and "chunk_id" in r["payload"]
            ]

    async def delete_by_doc_id(self, doc_id: str) -> None:
        if not self._initialized:
            return
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{self.url}/collections/{self.collection}/points/delete?wait=true",
                json={"filter": {"must": [{"key": "doc_id", "match": {"value": doc_id}}]}},
            )
            resp.raise_for_status()

    async def clear(self) -> None:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.delete(f"{self.url}/collections/{self.collection}")
        self._initialized = False
