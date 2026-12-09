from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_end_to_end_upload_chat_and_delete():
    # Health & UI
    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200

    doc_content = (
        "# Architecture Specification\n\n"
        "## Database\n"
        "The primary database is PostgreSQL 16 with read replicas in us-east-1.\n\n"
        "## Caching\n"
        "Redis 7.2 caches session tokens with a 30-minute TTL.\n"
    ).encode("utf-8")

    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("arch.md", doc_content, "text/markdown")},
    )
    assert upload_resp.status_code == 200
    analysis = upload_resp.json()
    doc_id = analysis["document_id"]
    assert analysis["filename"] == "arch.md"
    assert analysis["total_chunks"] >= 2

    # List & inspect chunks
    list_resp = client.get("/api/documents")
    assert any(d["document_id"] == doc_id for d in list_resp.json())

    chunks_resp = client.get(f"/api/documents/{doc_id}/chunks", params={"q": "Redis"})
    assert chunks_resp.status_code == 200
    assert any("Redis 7.2" in c["text"] for c in chunks_resp.json())

    # Relevant question
    chat_ok = client.post(
        "/api/chat",
        json={"document_id": doc_id, "question": "What database and version is used?"},
    )
    assert chat_ok.status_code == 200
    body_ok = chat_ok.json()
    assert body_ok["answered"] is True
    assert "PostgreSQL 16" in body_ok["answer"]
    assert len(body_ok["relevant_chunks"]) >= 1
    assert "PostgreSQL 16" in body_ok["relevant_chunks"][0]["chunk"]["text"]
    assert body_ok["metrics"]["hits"] >= 1
    assert body_ok["metrics"]["rrs"] > 0.0
    assert body_ok["metrics"]["correctness"] > 0.0
    assert body_ok["metrics"]["groundedness"] > 0.0

    # Irrelevant question -> rejected
    chat_no = client.post(
        "/api/chat",
        json={"document_id": doc_id, "question": "Who won the 1998 World Cup?"},
    )
    assert chat_no.status_code == 200
    body_no = chat_no.json()
    assert body_no["answered"] is False
    assert body_no["relevant_chunks"] == []
    assert body_no["metrics"]["hits"] == 0
    assert body_no["metrics"]["rrs"] == 0.0
    assert body_no["metrics"]["correctness"] == 0.0
    assert body_no["metrics"]["groundedness"] == 0.0

    # Delete
    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
