# Changelog

## 1.0.0 — Curriculum transformation (December 2026)

### Added
- `src/rag_engineering` — reusable package: schemas, text, chunking (5 strategies), ids, lexicon (inverted index/BM25/TF-IDF), embeddings (hash + cache + sentence-transformers), stores (memory/persistent/FAISS), retrieval (dense/BM25/hybrid RRF/MMR/rerank), security (tenants, request-scoped auth, fail-closed), metrics (P@k/R@k/MRR/MAP/nDCG + generation), evaluation (datasets/runner), generation (context/extractive/abstention), ingestion (idempotent pipeline).
- `tests/` — 190+ tests incl. two-tenant security regression suite and hand-verified metric math.
- `projects/01..06` — six projects; capstone is a runnable FastAPI service with Docker, compose, and API tests.
- `datasets/rag-roadmap-core` — 50-question/50-chunk eval dataset (9 categories) + EN/BN bilingual pairs.
- `benchmarks/` — retrieval comparison + chunking ablation with recorded results and environment.
- `docs/` — audit, implementation plan, coverage matrix, architecture, security, troubleshooting, 4 book guides, research library.
- `resources/` — 100-question interview bank, quiz index.
- CI workflow (Python 3.10–3.12), pyproject with extras, .env.example, CONTRIBUTING, SECURITY, Dockerfile, compose.

### Fixed (audit findings)
- F1 YOUR_USERNAME placeholders → real links; F2 fictional tree → real structure; F3 no infra → full scaffolding; F4 eval suite; F5 capstone app; F6 multimodal complete; **F7 shared-state filter mutation + unfiltered sparse branch → request-scoped authorization on every branch (regression-tested)**; F8 persistent idempotent ingestion; F9 outdated imports replaced by maintained primitives; F10 claims → measured/labeled; F11 anchors; F12 naming; F13 runnable software everywhere; F15 history/ownership/license preserved.

### Removed
- Dead links, placeholder badges, unverified free-tier/version claims, references to nonexistent files.

### Verified
- All README/doc links resolve (automated check)
- 200+ tests green across Python 3.12
- Benchmarks recorded with environment
