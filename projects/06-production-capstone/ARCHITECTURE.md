# Capstone Architecture
- API layer (FastAPI): typed models, bearer auth, fail-closed principal resolution
- Retrieval: HybridRetriever (dense + BM25, RRF); allow-lists applied inside every branch
- Generation: ExtractiveProvider (deterministic, citations, abstention) — swap via GenerationProvider
- State: in-memory stores (swap PersistentVectorStore/Qdrant for production)
- Tests: endpoint contract + two-tenant isolation + auth failures
- Deploy: Dockerfile (non-root, healthcheck) + compose (limits, volume)
Limitations honestly listed in README; hardening checklist in docs/architecture/security.md.
