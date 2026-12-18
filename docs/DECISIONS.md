# Architecture Decision Records (condensed)
1. **HashEmbedder default** — deterministic, keyless baseline; honestly labeled lexical. Swap via [local].
2. **RRF over score fusion** — rank-based, scale-free; hand-verified.
3. **Authorization inside stores/retrievers** — fail-closed by construction, not post-filtered.
4. **ExtractiveProvider default** — deterministic teaching generator; LLM adapters behind the same interface.
5. **Persistent JSON store** — durable-commit/snapshot concepts without a server dependency.
6. **In-memory demo tokens** — teaching only; OIDC/JWT in production (SECURITY.md).
7. **Two benchmark harnesses, recorded with environment** — no invented numbers.
8. **Modules import src/rag_engineering** — one source of truth, no divergent copies.
