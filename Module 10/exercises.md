# Module 10 — Exercises

1. **Add DELETE /documents/{id}** to the capstone wired to `IngestionPipeline.delete_document`; test that both index branches stay in sync.
2. **Cache with isolation**: add a query cache keyed by `tenant_cache_key`; prove tenant A can never read tenant B's entry.
3. **Provider swap**: replace `ExtractiveProvider` with an LLM adapter behind `GenerationProvider`; the whole test suite must still pass.
4. **p95 instrumentation**: add latency middleware; record before/after adding a reranker in `benchmarks/results/`.
5. **Rate limiting**: token-bucket per API key; test 429 behavior.
6. **OIDC design** (no code): write what changes in `get_principal` for a real identity provider.
