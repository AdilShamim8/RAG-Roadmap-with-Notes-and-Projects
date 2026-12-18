"""Retrieval strategies: dense, keyword, hybrid fusion (RRF), MMR and reranking.

All strategies speak the same interface (``retrieve(query, top_k, allowed_ids)``)
and all of them take the authorization allow-list — the fix for the audit's F7
defect class. Fusion combines *rankings* (not raw scores), which makes it robust
to incomparable score scales between lexical and dense retrievers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .embeddings import EmbeddingProvider, HashEmbedder, cosine_similarity_matrix
from .lexicon import BM25, InvertedIndex
from .schemas import Chunk, RetrievedChunk
from .stores import InMemoryVectorStore, VectorStore


class Retriever(ABC):
    """Common retrieval interface with mandatory authorization support."""

    name: str = "retriever"

    @abstractmethod
    def retrieve(
        self, query: str, top_k: int = 5, allowed_ids: set[str] | None = None
    ) -> list[RetrievedChunk]:
        """Return ranked chunks. ``allowed_ids`` enforces tenant isolation."""


@dataclass
class DenseRetriever(Retriever):
    """Embedding-based semantic retrieval over a VectorStore."""

    store: VectorStore
    name: str = "dense"

    def retrieve(self, query: str, top_k: int = 5, allowed_ids: set[str] | None = None) -> list[RetrievedChunk]:
        results = self.store.search(query, top_k=top_k, allowed_ids=allowed_ids)
        return [
            RetrievedChunk(chunk=c, score=float(s), strategy=self.name, rank=i)
            for i, (c, s) in enumerate(results)
        ]


@dataclass
class BM25Retriever(Retriever):
    """Lexical BM25 retrieval over chunk texts held in an InvertedIndex."""

    index: InvertedIndex = field(default_factory=InvertedIndex)
    chunks: dict[str, Chunk] = field(default_factory=dict)
    bm25: BM25 | None = None
    name: str = "bm25"

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Index chunks (idempotent by chunk id)."""
        for c in chunks:
            if c.id in self.chunks:
                self.index.remove(c.id)
            self.index.add(c.id, c.content)
            self.chunks[c.id] = c
        self.bm25 = BM25(index=self.index)

    def retrieve(self, query: str, top_k: int = 5, allowed_ids: set[str] | None = None) -> list[RetrievedChunk]:
        if self.bm25 is None:
            self.bm25 = BM25(index=self.index)
        results = self.bm25.search(query, top_k=top_k, allowed_ids=allowed_ids)
        return [
            RetrievedChunk(chunk=self.chunks[d], score=float(s), strategy=self.name, rank=i)
            for i, (d, s) in enumerate(results)
            if s > 0
        ]


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60,
) -> dict[str, float]:
    """RRF (Cormack et al., 2009): score(d) = sum over lists of 1/(k + rank(d)).

    Rank-based, so it needs no score normalization across retrievers —
    the reason RRF is the safest default fusion. ``k=60`` is the paper's value.
    """
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return fused


@dataclass
class HybridRetriever(Retriever):
    """Hybrid retrieval: parallel lexical + dense, fused with RRF.

    Both branches receive ``allowed_ids`` — the sparse branch is *never* left
    unfiltered (the exact defect audited as F7 in the original capstone code).
    """

    dense: DenseRetriever
    lexical: BM25Retriever
    rrf_k: int = 60
    candidate_k: int = 20
    name: str = "hybrid"

    def retrieve(self, query: str, top_k: int = 5, allowed_ids: set[str] | None = None) -> list[RetrievedChunk]:
        dense_results = self.dense.retrieve(query, top_k=self.candidate_k, allowed_ids=allowed_ids)
        lexical_results = self.lexical.retrieve(query, top_k=self.candidate_k, allowed_ids=allowed_ids)
        rankings = [
            [r.chunk.id for r in dense_results],
            [r.chunk.id for r in lexical_results],
        ]
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)
        order = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:top_k]
        chunk_lookup = {r.chunk.id: r for r in dense_results + lexical_results}
        return [
            RetrievedChunk(
                chunk=chunk_lookup[cid].chunk,
                score=score,
                strategy=self.name,
                rank=i,
            )
            for i, (cid, score) in enumerate(order)
        ]


@dataclass
class MMRRetriever(Retriever):
    """Maximal Marginal Relevance: relevance + diversity on top of dense candidates.

    score = lambda * sim(query, d) - (1 - lambda) * max sim(d, selected)
    Lambda = 1 reduces to plain relevance; 0 maximizes diversity.
    """

    store: VectorStore
    embedder: EmbeddingProvider = field(default_factory=lambda: HashEmbedder())
    lambda_mult: float = 0.7
    candidate_k: int = 20
    name: str = "mmr"

    def retrieve(self, query: str, top_k: int = 5, allowed_ids: set[str] | None = None) -> list[RetrievedChunk]:
        candidates = self.store.search(query, top_k=self.candidate_k, allowed_ids=allowed_ids)
        if not candidates:
            return []
        chunk_ids = [c.id for c, _ in candidates]
        cand_matrix = self.embedder.embed_documents([c.content for c, _ in candidates])
        q = self.embedder.embed_query(query)
        rel = cand_matrix @ q
        selected: list[int] = []
        remaining = list(range(len(candidates)))
        while len(selected) < min(top_k, len(candidates)):
            def mmr_score(i: int) -> float:
                if not selected:
                    return rel[i]
                sims = [float(cand_matrix[i] @ cand_matrix[j]) for j in selected]
                return self.lambda_mult * rel[i] - (1 - self.lambda_mult) * max(sims)

            best = max(remaining, key=mmr_score)
            selected.append(best)
            remaining.remove(best)
        return [
            RetrievedChunk(
                chunk=candidates[i][0],
                score=float(rel[i]),
                strategy=self.name,
                rank=rank,
            )
            for rank, i in enumerate(selected)
        ]


@dataclass
class CrossEncoderReranker:
    """Reranks (query, chunk) pairs with a scoring function.

    The default scorer is a deterministic lexical overlap function so the
    curriculum's examples run without model downloads. Swap ``scorer`` for a
    real cross-encoder (e.g., via sentence-transformers) in the [local] labs.
    """

    scorer: object | None = None

    def __post_init__(self) -> None:
        if self.scorer is None:
            self.scorer = self._lexical_scorer

    @staticmethod
    def _lexical_scorer(query: str, text: str) -> float:
        from .text import tokenize

        q, t = set(tokenize(query)), set(tokenize(text))
        if not q:
            return 0.0
        return len(q & t) / len(q)

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        scored = [(self.scorer(query, rc.chunk.content), rc) for rc in candidates]
        scored.sort(key=lambda x: -x[0])
        return [
            RetrievedChunk(
                chunk=rc.chunk, score=float(s), strategy=f"{rc.strategy}+rerank", rank=i
            )
            for i, (s, rc) in enumerate(scored[:top_k])
        ]


@dataclass
class HybridRerankRetriever(Retriever):
    """The full pipeline: hybrid retrieval, then cross-encoder reranking."""

    hybrid: HybridRetriever
    reranker: CrossEncoderReranker = field(default_factory=CrossEncoderReranker)
    name: str = "hybrid_rerank"

    def retrieve(self, query: str, top_k: int = 5, allowed_ids: set[str] | None = None) -> list[RetrievedChunk]:
        candidates = self.hybrid.retrieve(query, top_k=max(top_k * 3, 10), allowed_ids=allowed_ids)
        return self.reranker.rerank(query, candidates, top_k=top_k)


def build_retrievers(
    chunks: list[Chunk], embedder: EmbeddingProvider | None = None
) -> dict[str, Retriever]:
    """Convenience factory: build all base retrievers over the same chunk set."""
    embedder = embedder or HashEmbedder()
    store = InMemoryVectorStore(embedder)
    store.upsert(chunks)
    dense = DenseRetriever(store=store)
    lexical = BM25Retriever()
    lexical.add_chunks(chunks)
    hybrid = HybridRetriever(dense=dense, lexical=lexical)
    mmr = MMRRetriever(store=store, embedder=embedder)
    hybrid_rr = HybridRerankRetriever(hybrid=hybrid)
    return {"dense": dense, "bm25": lexical, "hybrid": hybrid, "mmr": mmr, "hybrid_rerank": hybrid_rr}
