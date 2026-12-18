# Project 3 — Hybrid Search Comparison Lab

**Problem:** compare BM25, dense, hybrid, and reranked retrieval on a consistent corpus with real metrics.
**Implementation:** `benchmarks/retrieval_comparison.py` + `src/rag_engineering/retrieval.py`.
**Run:** `python benchmarks/retrieval_comparison.py` (results recorded in benchmarks/results/).
**Knobs:** embedder, chunking, candidate_k, final_k, reranker, token budget (build_retrievers + evaluator).
**Tests:** `tests/test_retrieval.py` (RRF math, authorization on every strategy).
**Recorded result (HashEmbedder lexical baseline):** BM25 MRR 0.852 > hybrid_rerank 0.745 > hybrid 0.680 > dense 0.497 — with a *lexical* dense branch, fusion can't help; rerun with neural embedders.
**Common failures:** branch agreement (fusion noise), reranker domain mismatch, candidate starvation.
**Extensions:** add sentence-transformers; add per-category breakdowns; export CSV per run.
