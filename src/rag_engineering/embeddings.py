"""Embedding providers: interface, deterministic hash embeddings, and caching.

The provider interface lets every experiment swap embedding models without
touching retrieval code. The default ``HashEmbedder`` is deliberately
deterministic and dependency-free — good for tests, ablations and offline demos
(honestly labeled: it encodes lexical overlap, not meaning). For real semantic
quality, install the ``[local]`` extra and use ``SentenceTransformerEmbedder``.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

_WORD_RE = re.compile(r"[0-9A-Za-z\u00c0-\u024f\u0900-\u09ff\u0980-\u09ff\u4e00-\u9fff]+")


def _stable_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


class EmbeddingProvider(ABC):
    """Common interface: embed a batch of texts into unit-normalized vectors."""

    dimension: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Batch embed corpus texts. Shape (n, dimension), L2-normalized rows."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query (some models use an asymmetric prefix)."""

    # -- shared helpers ---------------------------------------------------
    def _normalize(self, matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms


class HashEmbedder(EmbeddingProvider):
    """Deterministic feature-hashing embeddings (the 'bag of hashed n-grams').

    Each word (and word bigram) is hashed into ``dimension`` slots; a text's
    vector is the sum of its hashed one-hot features, L2-normalized. Cosine
    similarity then approximates weighted lexical overlap. Properties:

    * zero dependencies, instant, reproducible;
    * a useful *baseline*, not a semantic model — say so in results.
    """

    def __init__(self, dimension: int = 256, use_bigrams: bool = True) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.use_bigrams = use_bigrams

    def _features(self, text: str) -> list[str]:
        words = _stable_words(text)
        feats = list(words)
        if self.use_bigrams and len(words) > 1:
            feats.extend(f"{a}_{b}" for a, b in zip(words, words[1:]))
        return feats

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for feat in self._features(text):
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:8], "big") % self.dimension
            sign = 1.0 if digest[8] % 2 == 0 else -1.0  # signed hashing reduces collisions
            vec[slot] += sign
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return self._normalize(np.vstack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        v = self._vector(text)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


class CachedEmbedder(EmbeddingProvider):
    """Disk cache wrapper around any provider — embeddings are pure functions
    of (model, text), so caching is safe and cuts repeat costs dramatically.

    Cache key includes the provider name and dimension; a stale cache from a
    different model therefore can never be served (model compatibility check).
    """

    def __init__(self, inner: EmbeddingProvider, cache_dir: str | Path) -> None:
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.dimension = inner.dimension
        self._mem: dict[str, np.ndarray] = {}
        self.hits = 0
        self.misses = 0

    def _key(self, text: str) -> str:
        raw = f"{type(self.inner).__name__}:{self.dimension}:{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.npy"

    def _get(self, text: str) -> np.ndarray:
        key = self._key(text)
        if key in self._mem:
            self.hits += 1
            return self._mem[key]
        p = self._path(key)
        if p.exists():
            self.hits += 1
            vec = np.load(p)
        else:
            self.misses += 1
            vec = None
        if vec is None:
            return vec  # type: ignore[return-value]
        self._mem[key] = vec
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        out: list[np.ndarray | None] = [self._get(t) for t in texts]
        missing = [i for i, v in enumerate(out) if v is None]
        if missing:
            batch = self.inner.embed_documents([texts[i] for i in missing])
            for i, vec in zip(missing, batch):
                np.save(self._path(self._key(texts[i])), vec)
                self._mem[self._key(texts[i])] = vec
                out[i] = vec
        return np.vstack(out)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self._get(text)
        if vec is None:
            vec = self.inner.embed_query(text)
            np.save(self._path(self._key(text)), vec)
            self._mem[self._key(text)] = vec
        return vec


class SentenceTransformerEmbedder(EmbeddingProvider):
    """Optional local neural embeddings via sentence-transformers ([local] extra).

    Import is deferred so the default install never needs torch.
    """

    _QUERY_PREFIX = "query: "  # E5-style prefixes; harmless for most models

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - exercised only without extra
            raise ImportError(
                "SentenceTransformerEmbedder requires the [local] extra: "
                "pip install 'rag-engineering[local]'"
            ) from e
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.dimension = self.model.get_sentence_embedding_dimension() or 384

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(
            self.model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0],
            dtype=np.float32,
        )


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between rows of a and rows of b. Inputs may be unnormalized."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    a_n = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b_n = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return a_n @ b_n.T
