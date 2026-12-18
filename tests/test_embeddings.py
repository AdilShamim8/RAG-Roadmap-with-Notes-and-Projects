"""Tests for embedding providers, caching and similarity math."""

from __future__ import annotations

import numpy as np
import pytest

from rag_engineering.embeddings import (
    CachedEmbedder,
    EmbeddingProvider,
    HashEmbedder,
    cosine_similarity_matrix,
)


class TestHashEmbedder:
    def test_shape_and_normalization(self):
        emb = HashEmbedder(dimension=64)
        m = emb.embed_documents(["hello world", "goodbye world"])
        assert m.shape == (2, 64)
        norms = np.linalg.norm(m, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_deterministic(self):
        emb = HashEmbedder()
        a = emb.embed_query("stable text")
        b = emb.embed_query("stable text")
        assert np.array_equal(a, b)

    def test_identical_texts_identical_vectors(self):
        emb = HashEmbedder(dimension=128)
        m = emb.embed_documents(["same same", "same same"])
        assert np.allclose(m[0], m[1])

    def test_lexical_overlap_scores_higher_than_disjoint(self):
        emb = HashEmbedder(dimension=512)
        q = emb.embed_query("vector search engine")
        hit = emb.embed_documents(["vector search with an engine"])[0]
        miss = emb.embed_documents(["recipe for apple pie"])[0]
        assert float(q @ hit) > float(q @ miss)

    def test_empty_batch(self):
        m = HashEmbedder().embed_documents([])
        assert m.shape == (0, 256)

    def test_bad_dimension(self):
        with pytest.raises(ValueError):
            HashEmbedder(dimension=0)

    def test_case_and_punctuation_insensitive(self):
        emb = HashEmbedder()
        a = emb.embed_query("Vector, Search!")
        b = emb.embed_query("vector search")
        assert np.allclose(a, b, atol=1e-6)


class TestCachedEmbedder:
    def test_cache_hits_avoid_recompute(self, tmp_path):
        calls = {"n": 0}

        class Counting(HashEmbedder):
            def embed_documents(self, texts):
                calls["n"] += 1
                return super().embed_documents(texts)

        inner = Counting(dimension=32)
        cached = CachedEmbedder(inner, tmp_path / "cache")
        texts = ["alpha", "beta"]
        cached.embed_documents(texts)
        cached.embed_documents(texts)  # second call: pure cache
        assert calls["n"] == 1
        assert cached.hits >= 2 and cached.misses == 2

    def test_cache_persists_across_instances(self, tmp_path):
        CachedEmbedder(HashEmbedder(dimension=32), tmp_path / "c").embed_documents(["persist me"])
        second = CachedEmbedder(HashEmbedder(dimension=32), tmp_path / "c")
        v = second.embed_query("persist me")
        assert second.hits == 1 and second.misses == 0
        assert float(np.linalg.norm(v)) == pytest.approx(1.0, abs=1e-5)

    def test_model_compatibility_keyed(self, tmp_path):
        """Cache entries from a different model config must never be served."""
        CachedEmbedder(HashEmbedder(dimension=32), tmp_path / "c").embed_documents(["text"])
        other = CachedEmbedder(HashEmbedder(dimension=64), tmp_path / "c")
        other.embed_documents(["text"])
        assert other.misses == 1  # dimension is part of the key: no stale hit


class TestSimilarityMath:
    def test_orthogonal(self):
        a = np.array([[1.0, 0.0]])
        b = np.array([[0.0, 1.0]])
        assert cosine_similarity_matrix(a, b)[0, 0] == pytest.approx(0.0, abs=1e-9)

    def test_identical_direction(self):
        a = np.array([[3.0, 4.0]])  # unnormalized on purpose
        b = np.array([[6.0, 8.0]])
        assert cosine_similarity_matrix(a, b)[0, 0] == pytest.approx(1.0)

    def test_opposite(self):
        a = np.array([[1.0, 1.0]])
        b = np.array([[-1.0, -1.0]])
        assert cosine_similarity_matrix(a, b)[0, 0] == pytest.approx(-1.0)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            cosine_similarity_matrix(np.zeros((1, 3)), np.zeros((1, 4)))


def test_provider_interface_abstract():
    with pytest.raises(TypeError):
        EmbeddingProvider()  # type: ignore[abstract]
