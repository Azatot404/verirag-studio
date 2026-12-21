from __future__ import annotations

import time
import uuid
from collections import deque
from contextlib import contextmanager
from typing import Deque, Dict, Iterator, List

from pydantic import BaseModel, Field


class SpanRecord(BaseModel):
    name: str
    duration_ms: float
    metadata: Dict[str, str] = Field(default_factory=dict)


class TraceRecord(BaseModel):
    trace_id: str
    operation: str
    query: str
    provider: str
    model: str
    total_ms: float
    spans: List[SpanRecord] = Field(default_factory=list)
    status: str = "ok"
    created_at: float = Field(default_factory=time.time)


class TraceStore:
    """In-memory ring buffer for recent RAG and Eval execution traces."""

    def __init__(self, max_traces: int = 200) -> None:
        self._traces: Deque[TraceRecord] = deque(maxlen=max_traces)

    def add(self, trace: TraceRecord) -> None:
        self._traces.appendleft(trace)

    def list_traces(self, limit: int = 50) -> List[TraceRecord]:
        return list(self._traces)[:limit]

    def clear(self) -> None:
        self._traces.clear()


class TraceBuilder:
    """Helper to record spans within a single request."""

    def __init__(self, operation: str, query: str, provider: str, model: str) -> None:
        self.trace_id = uuid.uuid4().hex[:12]
        self.operation = operation
        self.query = query
        self.provider = provider
        self.model = model
        self.spans: List[SpanRecord] = []
        self._start = time.perf_counter()

    @contextmanager
    def span(self, name: str, **metadata: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            self.spans.append(SpanRecord(name=name, duration_ms=elapsed, metadata=metadata))

    def finish(self, status: str = "ok") -> TraceRecord:
        total_ms = round((time.perf_counter() - self._start) * 1000, 2)
        return TraceRecord(
            trace_id=self.trace_id,
            operation=self.operation,
            query=self.query,
            provider=self.provider,
            model=self.model,
            total_ms=total_ms,
            spans=self.spans,
            status=status,
        )


trace_store = TraceStore()
