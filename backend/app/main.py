from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import knowledge_store, router
from app.core.config import get_settings
from app.llm.providers import get_provider
from data.seed_docs import SEED_DOCUMENTS


async def seed_initial_documents() -> None:
    if knowledge_store.list_documents():
        return
    cfg = get_settings()
    provider = get_provider(settings=cfg)
    for doc in SEED_DOCUMENTS:
        await knowledge_store.ingest(
            doc,
            provider=provider,
            chunk_size=cfg.default_chunk_size,
            chunk_overlap=cfg.default_chunk_overlap,
        )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await seed_initial_documents()
    yield


def create_app() -> FastAPI:
    cfg = get_settings()
    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Hybrid RAG & LLM Evaluation Studio (BM25 + Dense RRF, Ollama/vLLM/OpenAI, LLM-as-a-Judge)",
        lifespan=lifespan,
    )

    origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router, prefix=cfg.api_prefix)
    return app


app = create_app()
