from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def test_health_and_seeded_documents(client: TestClient) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["documents"] >= 4
    assert data["chunks"] >= 4


def test_ingest_query_and_delete_lifecycle(client: TestClient) -> None:
    ingest = client.post(
        "/api/v1/documents",
        json={
            "title": "MES Sync Spec",
            "source": "erp/mes-sync.md",
            "content": "MES/APS synchronizes production orders with 1C:ERP every 30 seconds via Redis queues.",
        },
    )
    assert ingest.status_code == 200
    doc_id = ingest.json()["doc_id"]

    query_resp = client.post(
        "/api/v1/query",
        json={"query": "How does MES/APS synchronize with 1C:ERP?", "mode": "hybrid", "top_k": 3},
    )
    assert query_resp.status_code == 200
    body = query_resp.json()
    assert body["abstained"] is False
    assert len(body["citations"]) >= 1
    assert "Redis" in body["answer"] or "1C:ERP" in body["answer"]

    delete_resp = client.delete(f"/api/v1/documents/{doc_id}")
    assert delete_resp.status_code == 200


def test_abstention_on_out_of_domain_query(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/query",
        json={"query": "What is the exact price of the Enterprise Platinum plan in Mars?", "mode": "hybrid"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is True
    assert data["confidence"] == 0.0


def test_sse_streaming_query(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/api/v1/query/stream",
        json={"query": "How does VeriRAG combine BM25 and dense vector search?", "mode": "hybrid"},
    ) as resp:
        assert resp.status_code == 200
        raw_text = "".join(resp.iter_text())
        assert "event: retrieval" in raw_text
        assert "event: token" in raw_text
        assert "event: done" in raw_text


def test_golden_set_eval_regression_gate(client: TestClient) -> None:
    resp = client.post("/api/v1/evals/run", json={"mode": "hybrid", "top_k": 4})
    assert resp.status_code == 200
    summary = resp.json()
    assert summary["total_cases"] == 5
    assert summary["pass_rate"] >= 0.8
    assert summary["avg_faithfulness"] >= 4.0
    assert summary["avg_recall_at_k"] >= 0.8

    traces = client.get("/api/v1/traces")
    assert traces.status_code == 200
    assert len(traces.json()) >= 1
