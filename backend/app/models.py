from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

RetrievalMode = Literal["hybrid", "dense", "bm25"]


class DocumentInput(BaseModel):
    title: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=1)
    source: str = Field(default="manual")
    metadata: Dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    source: str
    index: int
    text: str
    heading: Optional[str] = None
    char_start: int
    char_end: int
    metadata: Dict[str, str] = Field(default_factory=dict)


class DocumentSummary(BaseModel):
    doc_id: str
    title: str
    source: str
    chunk_count: int
    char_count: int


class IngestResponse(BaseModel):
    doc_id: str
    title: str
    chunks_created: int


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rank: int


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_title: str
    snippet: str
    score: float


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    provider: Optional[Literal["mock", "ollama", "openai"]] = None
    model: Optional[str] = None


class RAGResponse(BaseModel):
    trace_id: str
    query: str
    mode: RetrievalMode
    answer: str
    citations: List[Citation]
    retrieved_chunks: List[RetrievedChunk]
    abstained: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    latency_ms: float
    provider: str
    model: str


class GoldenCase(BaseModel):
    case_id: str
    query: str
    expected_doc_titles: List[str] = Field(default_factory=list)
    expected_keywords: List[str] = Field(default_factory=list)
    should_abstain: bool = False
    reference_answer: str = ""


class EvalRunRequest(BaseModel):
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    provider: Optional[Literal["mock", "ollama", "openai"]] = None
    model: Optional[str] = None


class EvalCaseResult(BaseModel):
    case_id: str
    query: str
    passed: bool
    recall_at_k: float
    mrr: float
    faithfulness: float = Field(ge=1.0, le=5.0)
    relevance: float = Field(ge=1.0, le=5.0)
    abstained: bool
    should_abstain: bool
    latency_ms: float
    judge_reasoning: str
    answer_preview: str


class EvalRunSummary(BaseModel):
    run_id: str
    mode: RetrievalMode
    top_k: int
    provider: str
    model: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_recall_at_k: float
    avg_mrr: float
    avg_faithfulness: float
    avg_relevance: float
    p95_latency_ms: float
    results: List[EvalCaseResult]
