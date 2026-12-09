from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from fakes import build_service
from prism.api import create_app


def test_api_search_wire_shape(tmp_path) -> None:
    service, _store = asyncio.run(build_service(tmp_path))
    client = TestClient(create_app(service))

    response = client.post(
        "/api/v1/rag/search",
        json={"query": "ventricule gauche paroi epaisse"},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "sources", "abstained", "gate", "latency_ms"}
    assert body["abstained"] is False
    assert body["gate"] == "rerank"
    assert isinstance(body["answer"], str) and "[c1]" in body["answer"]
    assert isinstance(body["latency_ms"], int)
    assert body["sources"]
    assert set(body["sources"][0]) == {
        "citation_id",
        "document_id",
        "document_title",
        "section_path",
        "snippet",
    }


def test_api_empty_query_returns_400(tmp_path) -> None:
    service, _store = asyncio.run(build_service(tmp_path))
    client = TestClient(create_app(service))

    response = client.post("/api/v1/rag/search", json={"query": "   "})
    assert response.status_code == 400
    assert "query" in response.json()["detail"]


def test_api_ingest_list_status_and_reindex(tmp_path) -> None:
    service, _store = asyncio.run(build_service(tmp_path))
    client = TestClient(create_app(service))

    ingested = client.post(
        "/api/v1/rag/documents/ingest",
        json={
            "filename": "notes.md",
            "title": "Notes de nephrologie",
            "content": "# Nephrologie\nL'insuffisance renale se surveille par la creatinine.",
        },
    )
    assert ingested.status_code == 200
    document = ingested.json()
    assert document["status"] == "ready"
    assert document["chunk_count"] and document["chunk_count"] > 0

    listed = client.get("/api/v1/rag/documents")
    assert listed.status_code == 200
    assert any(item["id"] == document["id"] for item in listed.json())

    fetched = client.get(f"/api/v1/rag/documents/{document['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["title"] == "Notes de nephrologie"

    status = client.get(f"/api/v1/rag/documents/{document['id']}/status")
    assert status.status_code == 200
    assert status.json()["status"] == "ready"

    reindexed = client.post(f"/api/v1/rag/documents/{document['id']}/reindex")
    assert reindexed.status_code == 200
    assert reindexed.json()["id"] == document["id"]
    assert reindexed.json()["status"] == "ready"


def test_api_missing_document_returns_404(tmp_path) -> None:
    service, _store = asyncio.run(build_service(tmp_path))
    client = TestClient(create_app(service))
    response = client.get("/api/v1/rag/documents/does-not-exist")
    assert response.status_code == 404
