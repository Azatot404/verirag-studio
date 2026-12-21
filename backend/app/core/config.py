from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "VeriRAG Studio"
    app_version: str = "0.1.0"
    api_prefix: str = "/api/v1"

    # LLM & Embedding configuration
    llm_provider: Literal["mock", "ollama", "openai"] = "mock"
    llm_model: str = "qwen2.5:7b-instruct"
    embedding_model: str = "nomic-embed-text"

    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""

    # Vector Store configuration
    vector_store: Literal["memory", "qdrant"] = "memory"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "verirag_chunks"

    # RAG & Retrieval tuning
    default_chunk_size: int = 500
    default_chunk_overlap: int = 80
    default_top_k: int = 5
    rrf_k: int = 60

    # CORS
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
