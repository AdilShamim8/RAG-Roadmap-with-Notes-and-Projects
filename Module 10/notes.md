# Module 10 — Deep-Dive Notes: Production Capstone

> Runnable capstone: `projects/06-production-capstone/` (FastAPI service + tests). This file is the architecture walkthrough.

## 1. What the capstone demonstrates
The complete curriculum in one service: typed schemas, hybrid retrieval with RRF, request-scoped tenant authorization (the F7 remediation), extractive generation with abstention, health/readiness endpoints, Docker deployment, and a test suite including two-tenant security regressions.

## 2. Architecture

Offline (ingestion): documents → validate → normalize → chunk → metadata/provenance → embed → index (lexical + dense).
Online (query): request → authenticate → authorize (server-derived allow-list) → query → hybrid retrieval (both branches filtered) → context budget → generation → citation validation → answer or abstain.
Supporting: structured logs with redaction, request ids, latency reporting, health/ready probes, Docker healthcheck, resource limits in compose.

## 3. Security invariants (enforced by tests)
1. Authorization on every retrieval branch (lexical included — the original F7 defect).
2. Request-scoped filters; no shared-state mutation (concurrency-tested in `tests/test_security.py`).
3. Fail closed: unknown/missing token → 401, never anonymous.
4. Server-derived permissions; callers cannot smuggle filters (API signature has none).
5. Authorization-aware cache keys (`tenant_cache_key`).
6. Retrieved text is data: delimit, label, never execute (poison-doc test in M08).

## 4. API
- `GET /health`, `GET /ready` — liveness/readiness
- `POST /query` — answer + citations + status + latency (typed request/response models)
- `GET /search` — raw authorized retrieval
- `GET /documents` — authorized chunk inventory
Auth: bearer demo tokens (`RAG_DEMO_TOKEN_TENANT_A/B`); replace with OIDC/JWT in production.

## 5. Remaining hardening (honest list)
This is a reference service, NOT production-secure: no TLS termination, no rate limiting beyond compose limits, in-memory store (swap for Qdrant/pgvector), demo tokens instead of an IdP, no audit log persistence, no dependency-scanning pipeline. `docs/architecture/security.md` lists the hardening checklist.

## 6. Deployment
`docker compose up --build` → http://localhost:8000/docs . Healthcheck wired; volume for the data dir; non-root container user.

## 7. Exercises
1. Add `DELETE /documents/{id}` wired to the ingestion pipeline (deletion sync test).
2. Add a `/query` cache keyed by `tenant_cache_key`; prove isolation with two tenants.
3. Swap `ExtractiveProvider` for an LLM adapter behind the same interface; rerun the test suite (the contract must not change).
4. Add p95 latency middleware; record before/after numbers in `benchmarks/`.
5. Add rate limiting (token bucket per API key); test 429 behavior.
6. Write the OIDC integration design (no code needed): what changes in `get_principal`?
