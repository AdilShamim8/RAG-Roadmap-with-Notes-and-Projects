"""Tests for retrieval strategies: dense, BM25, hybrid RRF, MMR, reranking."""

from __future__ import annotations

import pytest

from rag_engineering.embeddings import HashEmbedder
from rag_engineering.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    HybridRerankRetriever,
    MMRRetriever,
    build_retrievers,
    reciprocal_rank_fusion,
)
from rag_engineering.schemas import Chunk, DocumentMetadata

CORPUS = [
    ("c-vec", "Vector databases store high-dimensional embeddings for similarity search", "public"),
    ("c-bm25", "BM25 is a bag-of-words ranking function used by search engines", "public"),
    ("c-sec", "Confidential merger plans for the acquisition target", "tenant-b"),
    ("c-rerank", "Cross-encoders jointly score query and document pairs for reranking", "public"),
    ("c-mmrdup", "Vector databases index embeddings for nearest neighbor search", "public"),
    ("c-cook", "Simmer the tomatoes with garlic and basil for twenty minutes", "public"),
]


def make_chunks():
    return [
        Chunk(
            id=cid,
            document_id="doc-1",
            content=text,
            index=i,
            metadata=DocumentMetadata(source=f"src/{cid}", tenant=tenant),
        )
        for i, (cid, text, tenant) in enumerate(CORPUS)
    ]


PUBLIC_IDS = {cid for cid, _, t in CORPUS if t == "public"}


@pytest.fixture()
def retrievers():
    return build_retrievers(make_chunks(), HashEmbedder(dimension=128))


class TestRRF:
    def test_hand_computed_value(self):
        # doc A at rank 1 in list1 and rank 2 in list2:
        # 1/61 + 1/62 = (62+61)/(61*62)
        fused = reciprocal_rank_fusion([["A", "B"], ["C", "A"]], k=60)
        assert fused["A"] == pytest.approx(1 / 61 + 1 / 62)
        assert fused["B"] == pytest.approx(1 / 62)
        assert fused["C"] == pytest.approx(1 / 61)

    def test_agreement_beats_single_list(self):
        fused = reciprocal_rank_fusion([["A", "B", "C"], ["B", "A", "C"]])
        # A: 1/61+1/62, B: 1/62+1/61 -> tie; both above C (1/63+1/63)
        assert fused["A"] == fused["B"]
        assert fused["A"] > fused["C"]

    def test_empty(self):
        assert reciprocal_rank_fusion([]) == {}


class TestDenseRetriever:
    def test_relevant_top_result(self, retrievers):
        out = retrievers["dense"].retrieve("how do vector databases search embeddings", top_k=3)
        assert out[0].chunk.id in ("c-vec", "c-mmrdup")

    def test_authorization_blocks_tenant_b(self, retrievers):
        out = retrievers["dense"].retrieve("confidential merger acquisition plans", top_k=5, allowed_ids=PUBLIC_IDS)
        assert out, "should find public results"
        assert all(rc.chunk.id not in {"c-sec"} for rc in out)


class TestBM25Retriever:
    def test_exact_term_match(self, retrievers):
        out = retrievers["bm25"].retrieve("BM25 ranking function", top_k=3)
        assert out[0].chunk.id == "c-bm25"

    def test_authorization_applies_to_lexical_too(self, retrievers):
        # THE F7 regression test: sparse branch must be filtered as well
        out = retrievers["bm25"].retrieve("confidential merger plans", top_k=5, allowed_ids=PUBLIC_IDS)
        assert out == [] or all(rc.chunk.id != "c-sec" for rc in out)
        # without restriction, the confidential doc IS findable (sanity)
        full = retrievers["bm25"].retrieve("confidential merger plans", top_k=5)
        assert full and full[0].chunk.id == "c-sec"


class TestHybridRetriever:
    def test_fusion_finds_both_branches_evidence(self, retrievers):
        out = retrievers["hybrid"].retrieve("ranking function for search", top_k=3)
        ids = [rc.chunk.id for rc in out]
        assert "c-bm25" in ids

    def test_both_branches_authorized(self, retrievers):
        # even with a query that matches the confidential doc lexically,
        # an authorized caller must never see it
        out = retrievers["hybrid"].retrieve("confidential merger plans acquisition", top_k=10, allowed_ids=PUBLIC_IDS)
        assert all(rc.chunk.id != "c-sec" for rc in out)


class TestMMR:
    def test_diversity_vs_relevance(self, retrievers):
        # two near-duplicate vector-DB chunks; with a low lambda MMR diversifies,
        # with the default (0.7) relevance dominates — verify both regimes.
        plain = retrievers["dense"].retrieve("vector database embeddings search", top_k=3)
        mmr = MMRRetriever(
            store=retrievers["dense"].store,
            embedder=HashEmbedder(dimension=128),
            lambda_mult=0.3,  # diversity-heavy
        ).retrieve("vector database embeddings search", top_k=3)
        plain_ids = [rc.chunk.id for rc in plain]
        mmr_ids = [rc.chunk.id for rc in mmr]
        assert mmr_ids[0] == plain_ids[0]  # most relevant still leads
        assert "c-vec" in mmr_ids
        # diversity-heavy MMR should not place both near-duplicates adjacent
        if plain_ids[1] == "c-mmrdup":
            assert mmr_ids[1] != "c-mmrdup"

    def test_lambda_one_equals_plain_relevance(self, retrievers):
        dense_order = [rc.chunk.id for rc in retrievers["dense"].retrieve("vector search", top_k=4)]
        mmr = MMRRetriever(
            store=retrievers["dense"].store,
            embedder=HashEmbedder(dimension=128),
            lambda_mult=1.0,
        )
        mmr_order = [rc.chunk.id for rc in mmr.retrieve("vector search", top_k=4)]
        assert mmr_order == dense_order


class TestReranker:
    def test_rerank_reorders_by_query_overlap(self):
        from rag_engineering.schemas import RetrievedChunk

        chunks = make_chunks()
        by_id = {c.id: c for c in chunks}
        candidates = [
            RetrievedChunk(chunk=by_id["c-cook"], score=0.9, strategy="dense"),
            RetrievedChunk(chunk=by_id["c-rerank"], score=0.5, strategy="dense"),
        ]
        out = CrossEncoderReranker().rerank("cross-encoder reranking query document pairs", candidates, top_k=2)
        assert out[0].chunk.id == "c-rerank"
        assert out[0].strategy == "dense+rerank"


class TestHybridRerank:
    def test_pipeline_returns_authorized_top_k(self, retrievers):
        out = retrievers["hybrid_rerank"].retrieve("BM25 ranking function search engines", top_k=3, allowed_ids=PUBLIC_IDS)
        assert len(out) <= 3
        assert all(rc.chunk.id != "c-sec" for rc in out)
        assert out[0].chunk.id == "c-bm25"


class TestFactory:
    def test_all_strategies_present(self, retrievers):
        assert set(retrievers) == {"dense", "bm25", "hybrid", "mmr", "hybrid_rerank"}

    @pytest.mark.parametrize("name", ["dense", "bm25", "hybrid", "mmr", "hybrid_rerank"])
    def test_every_strategy_respects_authorization(self, retrievers, name):
        out = retrievers[name].retrieve("merger acquisition confidential plans", top_k=10, allowed_ids=PUBLIC_IDS)
        assert all(rc.chunk.id != "c-sec" for rc in out), f"{name} leaked tenant-b content!"
