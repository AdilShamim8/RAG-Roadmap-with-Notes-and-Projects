"""rag_engineering: reusable RAG engineering primitives.

Single source of truth for the curriculum's modules and projects.
Subpackages:
    schemas      — typed document/chunk models
    text         — normalization and token analysis
    chunking     — token/character/sentence/recursive/semantic strategies
    ids          — stable, content-derived identifiers and hashing
    lexicon      — inverted index, TF-IDF, BM25
    embeddings   — provider interface, hash embeddings, caching
    stores       — in-memory, persistent and FAISS-backed vector stores
    retrieval    — dense/keyword retrieval, hybrid fusion (RRF), MMR, reranking
    security     — tenants, request-scoped authorization, fail-closed retrieval
    metrics      — P@k, R@k, MRR, MAP, nDCG@k and generation metrics
    evaluation   — dataset models, evaluation runner
"""

__version__ = "0.1.0"
