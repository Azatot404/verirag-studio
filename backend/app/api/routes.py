from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.core.config import get_settings
from app.core.tracing import TraceRecord, trace_store
from app.evals.engine import eval_runner, load_golden_set
from app.llm.providers import get_provider
from app.models import (
    Chunk,
    DocumentInput,
    DocumentSummary,
    EvalRunRequest,
    EvalRunSummary,
    GoldenCase,
    IngestResponse,
    QueryRequest,
    RAGResponse,
)
from app.rag.pipeline import RAGPipeline
from app.rag.retriever import KnowledgeStore

router = APIRouter()

knowledge_store = KnowledgeStore()
rag_pipeline = RAGPipeline(knowledge_store)


@router.get("/health")
async def health() -> dict:
    cfg = get_settings()
    return {
        "status": "ok",
        "app": cfg.app_name,
        "version": cfg.app_version,
        "provider": cfg.llm_provider,
        "vector_store": cfg.vector_store,
        "documents": len(knowledge_store.list_documents()),
        "chunks": len(knowledge_store.get_chunks()),
    }


@router.get("/documents", response_model=List[DocumentSummary])
async def list_documents() -> List[DocumentSummary]:
    return knowledge_store.list_documents()


@router.get("/documents/{doc_id}/chunks", response_model=List[Chunk])
async def list_document_chunks(doc_id: str) -> List[Chunk]:
    chunks = knowledge_store.get_chunks(doc_id=doc_id)
    if not chunks:
        raise HTTPException(status_code=404, detail="Document not found")
    return chunks


@router.post("/documents", response_model=IngestResponse)
async def ingest_document(doc: DocumentInput) -> IngestResponse:
    cfg = get_settings()
    provider = get_provider(settings=cfg)
    doc_id, count = await knowledge_store.ingest(
        doc,
        provider=provider,
        chunk_size=cfg.default_chunk_size,
        chunk_overlap=cfg.default_chunk_overlap,
    )
    return IngestResponse(doc_id=doc_id, title=doc.title, chunks_created=count)


@router.post("/documents/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)) -> IngestResponse:
    raw = await file.read()
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Only UTF-8 text/markdown files are supported") from exc
    if not content.strip():
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    cfg = get_settings()
    provider = get_provider(settings=cfg)
    doc = DocumentInput(
        title=file.filename or "uploaded-document.md",
        content=content,
        source=f"upload/{file.filename or 'file'}",
    )
    doc_id, count = await knowledge_store.ingest(
        doc,
        provider=provider,
        chunk_size=cfg.default_chunk_size,
        chunk_overlap=cfg.default_chunk_overlap,
    )
    return IngestResponse(doc_id=doc_id, title=doc.title, chunks_created=count)


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str) -> dict:
    deleted = await knowledge_store.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True, "doc_id": doc_id}


@router.post("/query", response_model=RAGResponse)
async def query_rag(req: QueryRequest) -> RAGResponse:
    return await rag_pipeline.query(req)


@router.post("/query/stream")
async def query_rag_stream(req: QueryRequest) -> StreamingResponse:
    return StreamingResponse(
        rag_pipeline.query_stream(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/evals/golden-set", response_model=List[GoldenCase])
async def get_golden_set() -> List[GoldenCase]:
    return load_golden_set()


@router.post("/evals/run", response_model=EvalRunSummary)
async def run_evals(req: Optional[EvalRunRequest] = None) -> EvalRunSummary:
    return await eval_runner.run(rag_pipeline, req or EvalRunRequest())


@router.get("/evals/history", response_model=List[EvalRunSummary])
async def get_eval_history() -> List[EvalRunSummary]:
    return eval_runner.list_runs()


@router.get("/traces", response_model=List[TraceRecord])
async def get_traces(limit: int = 50) -> List[TraceRecord]:
    return trace_store.list_traces(limit=limit)
