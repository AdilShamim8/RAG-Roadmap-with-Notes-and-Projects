"""Capstone API integration tests: endpoints, tenant isolation, fail-closed auth."""
import sys
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.main import app  # noqa: E402


from fastapi.testclient import TestClient


@pytest.fixture()
def client():
    return TestClient(app)


A = {"Authorization": "Bearer tenant-a-token"}
B = {"Authorization": "Bearer tenant-b-token"}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_ready(client):
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] is True


def test_query_answers_with_citations(client):
    r = client.post("/query", json={"question": "Where does the Acme wiki live?"}, headers=A)
    body = r.json()
    assert r.status_code == 200 and body["status"] == "answered"
    assert body["citations"] and body["citations"][0]["chunk_id"].startswith("a-")


def test_query_abstains_on_unknown(client):
    r = client.post("/query", json={"question": "What is the boiling point of tungsten?"}, headers=A)
    assert r.json()["status"] == "abstained"


def test_tenant_isolation_on_query(client):
    r = client.post("/query", json={"question": "When does the merger with BetaCorp close?"}, headers=B)
    assert r.status_code == 200
    body = r.json()
    for c in body["citations"]:
        assert c["chunk_id"].startswith("b-")  # tenant A's confidential merger doc must never appear


def test_tenant_isolation_on_search(client):
    r = client.get("/search", params={"q": "merger BetaCorp confidential layoffs benefits"}, headers=A)
    ids = [x["chunk_id"] for x in r.json()["results"]]
    assert all(i.startswith("a-") for i in ids)


def test_fail_closed_no_token(client):
    r = client.post("/query", json={"question": "anything"})
    assert r.status_code == 401


def test_fail_closed_bad_token(client):
    r = client.post("/query", json={"question": "anything"}, headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


def test_documents_respects_authorization(client):
    r = client.get("/documents", headers=A)
    assert all(i.startswith("a-") for i in r.json()["authorized_chunk_ids"])
