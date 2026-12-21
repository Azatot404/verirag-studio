from __future__ import annotations

from app.models import DocumentInput
from app.rag.chunker import chunk_document


def test_chunk_document_preserves_headings_and_overlap() -> None:
    doc = DocumentInput(
        title="Spec",
        source="spec.md",
        content=(
            "# Overview\n"
            + ("VeriRAG combines dense vector search and BM25 lexical scoring. " * 12)
            + "\n\n# Deployment\n"
            + ("Docker Compose runs the API, Qdrant, and Next.js frontend. " * 10)
        ),
    )
    doc_id, chunks = chunk_document(doc, chunk_size=250, chunk_overlap=50)
    assert doc_id
    assert len(chunks) >= 4
    headings = {c.heading for c in chunks}
    assert "Overview" in headings
    assert "Deployment" in headings
    assert all(c.doc_id == doc_id for c in chunks)
    assert all(len(c.text) <= 260 for c in chunks)


def test_chunk_document_deterministic_ids() -> None:
    doc = DocumentInput(title="Doc A", source="a.md", content="Short content for deterministic test.")
    id1, c1 = chunk_document(doc)
    id2, c2 = chunk_document(doc)
    assert id1 == id2
    assert c1[0].chunk_id == c2[0].chunk_id
