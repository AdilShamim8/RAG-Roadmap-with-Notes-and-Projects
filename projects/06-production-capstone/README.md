# Project 6 — Production Capstone: Enterprise Knowledge Assistant

A modular FastAPI reference service demonstrating the entire curriculum.

## Run (no API keys needed)

```bash
cd projects/06-production-capstone
pip install -e ".[api,dev]"   # from repo root
uvicorn app.main:app --reload
# docs: http://127.0.0.1:8000/docs
```

Or with Docker: `docker compose up --build` from the repo root.

## Try it

```bash
curl -H "Authorization: Bearer tenant-a-token" \
     -H "Content-Type: application/json" \
     -d '{"question": "Where does the Acme wiki live?"}' \
     http://127.0.0.1:8000/query
```

Demo tokens: `tenant-a-token`, `tenant-b-token` (demo-grade only — see SECURITY.md).

## Tests

```bash
python -m pytest tests/ -q
```

Covers: health/ready, answered/abstained queries, citations, two-tenant isolation on /query and /search, fail-closed auth (missing/bad token → 401), authorized document inventory.

## Limitations (honest)
In-memory store, demo bearer tokens, no TLS/rate limiting — a teaching reference of the *patterns*, not a hardened product. Hardening checklist: `docs/architecture/security.md`.
