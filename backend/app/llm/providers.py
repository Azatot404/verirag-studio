from __future__ import annotations

import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from typing import AsyncIterator, Dict, List, Optional

import httpx

from app.core.config import Settings, get_settings

TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9_]+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


class BaseLLMProvider(ABC):
    """Abstract interface for embedding and chat completion providers."""

    name: str
    model: str

    @abstractmethod
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate L2-normalized embeddings for a list of texts."""

    @abstractmethod
    async def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> str:
        """Generate a completion response."""

    async def chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> AsyncIterator[str]:
        """Stream response tokens; falls back to chunking non-streaming output."""
        full = await self.chat(system_prompt, user_prompt, json_mode=False, temperature=temperature)
        for token in full.split(" "):
            yield token + " "


class DeterministicMockProvider(BaseLLMProvider):
    """
    Offline deterministic provider for CI, unit tests, and zero-config demos.

    - Embeddings use a 128-dim signed feature-hashing projection over unigrams + bigrams,
      preserving lexical/semantic similarity without external APIs.
    - Chat parses grounded context blocks `[1] ...` to produce cited answers or abstains
      when lexical overlap is below threshold.
    - Judge prompts return calibrated structured JSON scores.
    """

    def __init__(self, model: str = "mock-rag-v1", dim: int = 128) -> None:
        self.name = "mock"
        self.model = model
        self.dim = dim

    def _embed_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = _tokenize(text)
        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        if not features:
            return vec
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]

    def _handle_judge(self, user_prompt: str) -> str:
        # Extract question, answer, and context sections from the judge prompt
        q_match = re.search(r"Question:\s*(.+?)\n", user_prompt, re.DOTALL)
        a_match = re.search(r"Answer:\s*(.+?)\nContext:", user_prompt, re.DOTALL)
        c_match = re.search(r"Context:\s*(.+)", user_prompt, re.DOTALL)

        question = q_match.group(1).strip() if q_match else ""
        answer = a_match.group(1).strip() if a_match else ""
        context = c_match.group(1).strip() if c_match else ""

        q_tokens = set(_tokenize(question))
        a_tokens = set(_tokenize(answer))
        c_tokens = set(_tokenize(context))

        abstained = "insufficient information" in answer.lower() or "недостаточно информации" in answer.lower()
        if abstained:
            faithfulness = 5.0
            relevance = 4.5 if len(q_tokens & c_tokens) < 2 else 2.5
            reasoning = "Model abstained due to insufficient supporting evidence in retrieved context."
        else:
            overlap_ac = len(a_tokens & c_tokens) / max(len(a_tokens), 1)
            overlap_qa = len(q_tokens & a_tokens) / max(len(q_tokens), 1)
            has_citation = bool(re.search(r"\[\d+\]", answer))
            faithfulness = min(5.0, round(2.5 + 2.0 * overlap_ac + (0.5 if has_citation else 0.0), 2))
            relevance = min(5.0, round(2.5 + 2.5 * overlap_qa, 2))
            reasoning = (
                f"Answer grounded in context (token overlap {overlap_ac:.0%}, "
                f"citations={'present' if has_citation else 'missing'})."
            )

        return json.dumps(
            {
                "faithfulness": faithfulness,
                "relevance": relevance,
                "reasoning": reasoning,
            }
        )

    async def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> str:
        if json_mode or "LLM-as-a-Judge" in system_prompt or "faithfulness" in system_prompt.lower():
            return self._handle_judge(user_prompt)

        # Parse [i] blocks and question
        q_match = re.search(r"Question:\s*(.+)$", user_prompt, re.DOTALL)
        question = q_match.group(1).strip() if q_match else user_prompt
        stop_words = {
            "the", "and", "for", "are", "what", "which", "how", "does", "with", "from",
            "that", "this", "have", "not", "into", "about", "exact",
            "что", "как", "для", "или", "какие", "какой", "какая", "где", "когда",
            "почему", "зачем", "сколько", "есть", "при", "под", "над", "про", "этого",
        }
        q_tokens = {t for t in _tokenize(question) if len(t) > 2 and t not in stop_words}

        blocks = re.findall(r"\[(\d+)\]\s*\(([^)]+)\)\s*(.+?)(?=\n\[\d+\]|\nQuestion:|\Z)", user_prompt, re.DOTALL)
        if not blocks:
            return "I don't have enough information in the knowledge base to answer this question."

        scored_sentences: List[tuple[int, str, str]] = []
        for idx_str, _title, body in blocks:
            sentences = re.split(r"(?<=[.!?])\s+", body.strip())
            for sent in sentences:
                s_tokens = set(_tokenize(sent))
                overlap = len(q_tokens & s_tokens)
                if overlap >= 2 or (len(q_tokens) <= 2 and overlap >= 1):
                    scored_sentences.append((overlap, idx_str, sent.strip()))

        if not scored_sentences:
            return "I don't have enough information in the knowledge base to answer this question."

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top = scored_sentences[:3]
        parts = [f"{sent} [{idx_str}]" for _, idx_str, sent in top]
        return " ".join(parts)


class OllamaProvider(BaseLLMProvider):
    """Local LLM & Embedding provider via Ollama HTTP API."""

    def __init__(self, base_url: str, model: str, embedding_model: str) -> None:
        self.name = "ollama"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embedding_model = embedding_model

    async def embed(self, texts: List[str]) -> List[List[float]]:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.embedding_model, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()
            return data["embeddings"]

    async def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> str:
        payload: Dict[str, object] = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            return resp.json()["message"]["content"]

    async def chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "stream": True,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield content


class OpenAICompatibleProvider(BaseLLMProvider):
    """OpenAI, vLLM, OpenRouter, or any OpenAI-compatible HTTP endpoint."""

    def __init__(self, base_url: str, api_key: str, model: str, embedding_model: str) -> None:
        self.name = "openai"
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.embedding_model = embedding_model

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def embed(self, texts: List[str]) -> List[List[float]]:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.base_url}/embeddings",
                headers=self._headers(),
                json={"model": self.embedding_model, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            return [item["embedding"] for item in data]

    async def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> str:
        payload: Dict[str, object] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]


def get_provider(
    provider_name: Optional[str] = None,
    model: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> BaseLLMProvider:
    cfg = settings or get_settings()
    chosen = provider_name or cfg.llm_provider
    chosen_model = model or cfg.llm_model

    if chosen == "ollama":
        return OllamaProvider(
            base_url=cfg.ollama_base_url,
            model=chosen_model,
            embedding_model=cfg.embedding_model,
        )
    if chosen == "openai":
        return OpenAICompatibleProvider(
            base_url=cfg.openai_base_url,
            api_key=cfg.openai_api_key,
            model=chosen_model,
            embedding_model=cfg.embedding_model,
        )
    return DeterministicMockProvider(model=model or "mock-rag-v1")
