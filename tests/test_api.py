from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app


def test_health_endpoint(monkeypatch):
    monkeypatch.setenv("RAG_ALLOW_LOCAL_EMBEDDINGS", "true")
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

