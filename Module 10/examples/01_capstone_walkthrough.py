"""Module 10 example: drive the capstone service in-process (no server needed)."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "projects" / "06-production-capstone"))
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
print("health:", client.get("/health").json()["status"])
for token, q in [("tenant-a-token", "Where does the Acme wiki live?"),
                 ("tenant-b-token", "When does the merger with BetaCorp close?")]:
    body = client.post("/query", json={"question": q}, headers={"Authorization": f"Bearer {token}"}).json()
    cites = [c["chunk_id"] for c in body["citations"]]
    print(f"[{token[:8]}] {body['status']:<9} {body['answer']!r:.70} citations={cites}")
print("bad token ->", client.post("/query", json={"question": "x"},
      headers={"Authorization": "Bearer nope"}).status_code, "(fail closed)")
print("\nFull interactive docs: run `uvicorn app.main:app` in projects/06-production-capstone/")
