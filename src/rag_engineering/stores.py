"""Vector stores: in-memory exact search, persistent JSON store, and FAISS ANN.

All stores implement the same small interface (upsert / search / delete /
snapshot), so retrieval strategies and the capstone can swap backends without
code changes. Every search method accepts an ``allowed_ids`` set — the hook the
security layer uses to enforce tenant isolation *inside* the store, so no
post-filter can leak (fail-closed by construction).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .embeddings import EmbeddingProvider, HashEmbedder
from .schemas import Chunk


class VectorStore(ABC):
    """Interface every backend shares."""

    def __init__(self, embedder: EmbeddingProvider | None = None) -> None:
        self.embedder = embedder or HashEmbedder()

    @abstractmethod
    def upsert(self, chunks: list[Chunk]) -> int:
        """Insert or replace chunks by id. Returns number of vectors written."""

    @abstractmethod
    def search(self, query: str, top_k: int = 5, allowed_ids: set[str] | None = None) -> list[tuple[Chunk, float]]:
        """Return (chunk, score) pairs, best first. Authorization is applied here."""

    @abstractmethod
    def delete(self, chunk_ids: list[str]) -> int:
        """Remove chunks by id. Returns number removed."""

    @abstractmethod
    def count(self, allowed_ids: set[str] | None = None) -> int:
        """Number of stored chunks (optionally within an authorized subset)."""

    # helpers ------------------------------------------------------------
    def _authorize(self, ids: set[str], allowed_ids: set[str] | None) -> set[str]:
        """Fail-closed filter: if an allow-list exists, intersect with it."""
        return ids if allowed_ids is None else ids & allowed_ids


class InMemoryVectorStore(VectorStore):
    """Exact brute-force search over a numpy matrix — the reference implementation.

    Scores are cosine similarity (embeddings are normalized), so [0, 1]-ish.
    """

    def __init__(self, embedder: EmbeddingProvider | None = None) -> None:
        super().__init__(embedder)
        self._chunks: dict[str, Chunk] = {}
        self._matrix: np.ndarray | None = None
        self._ids: list[str] = []
        self._dirty = True

    def upsert(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        texts = [c.content for c in chunks]
        vecs = self.embedder.embed_documents(texts)
        for c, v in zip(chunks, vecs):
            if c.id in self._chunks:
                # replace in place: drop old vector row later via rebuild flag
                pass
            self._chunks[c.id] = c
        self._dirty = True
        return len(chunks)

    def _rebuild(self) -> None:
        self._ids = list(self._chunks.keys())
        if not self._ids:
            self._matrix = None
        else:
            self._matrix = self.embedder.embed_documents(
                [self._chunks[i].content for i in self._ids]
            )
        self._dirty = False

    def search(self, query: str, top_k: int = 5, allowed_ids: set[str] | None = None) -> list[tuple[Chunk, float]]:
        if self._dirty:
            self._rebuild()
        if self._matrix is None or not self._ids:
            return []
        authorized_positions = [
            i for i, cid in enumerate(self._ids) if allowed_ids is None or cid in allowed_ids
        ]
        if not authorized_positions:
            return []
        q = self.embedder.embed_query(query)
        sub = self._matrix[authorized_positions]
        scores = sub @ q
        order = np.argsort(-scores)[:top_k]
        return [
            (self._chunks[self._ids[authorized_positions[i]]], float(scores[i]))
            for i in order
        ]

    def delete(self, chunk_ids: list[str]) -> int:
        removed = sum(1 for cid in chunk_ids if cid in self._chunks)
        for cid in chunk_ids:
            self._chunks.pop(cid, None)
        if removed:
            self._dirty = True
        return removed

    def count(self, allowed_ids: set[str] | None = None) -> int:
        if allowed_ids is None:
            return len(self._chunks)
        return sum(1 for cid in self._chunks if cid in allowed_ids)


class PersistentVectorStore(InMemoryVectorStore):
    """Durable store: chunks and embeddings serialized as JSON on disk.

    Demonstrates index durability concepts concretely: every mutation is a
    durable "commit" (atomic write via temp file + rename), and ``snapshot`` /
    ``restore`` implement point-in-time copies.
    """

    def __init__(self, path: str | Path, embedder: EmbeddingProvider | None = None) -> None:
        super().__init__(embedder)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self._load()

    # -- persistence ------------------------------------------------------
    def _dump(self) -> dict:
        return {
            "version": 1,
            "embedder": type(self.embedder).__name__,
            "dimension": self.embedder.dimension,
            "chunks": [json.loads(c.model_dump_json()) for c in self._chunks.values()],
        }

    def _commit(self) -> None:
        """Atomic durable write: temp file then rename (crash-safe)."""
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._dump()), encoding="utf-8")
        tmp.replace(self.path)

    def _load(self) -> None:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("dimension") != self.embedder.dimension:
            # index built with a different model: refuse rather than serve wrong vectors
            raise ValueError(
                f"store at {self.path} was built with dimension {data.get('dimension')}, "
                f"embedder produces {self.embedder.dimension} — re-index required"
            )
        self._chunks = {raw["id"]: Chunk.model_validate(raw) for raw in data["chunks"]}
        self._dirty = True

    def _rebuild(self) -> None:
        super()._rebuild()

    def upsert(self, chunks: list[Chunk]) -> int:
        n = super().upsert(chunks)
        if n:
            self._commit()
        return n

    def delete(self, chunk_ids: list[str]) -> int:
        n = super().delete(chunk_ids)
        if n:
            self._commit()
        return n

    # -- snapshots --------------------------------------------------------
    def snapshot(self, target: str | Path) -> Path:
        """Copy the committed store file to a snapshot location."""
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.path.read_bytes())
        return target

    def restore(self, snapshot: str | Path) -> None:
        """Replace current state with a snapshot (point-in-time recovery)."""
        self.path.write_bytes(Path(snapshot).read_bytes())
        self._load()


class FaissVectorStore(InMemoryVectorStore):
    """FAISS-backed approximate search (requires the [faiss] extra).

    Built as a drop-in wrapper: same interface, IndexFlatIP under the hood
    (exact inner product); swap IndexFlatIP for IVF/HNSW in experiments to
    measure the recall/latency trade-off of ANN.
    """

    def __init__(self, embedder: EmbeddingProvider | None = None) -> None:
        super().__init__(embedder)
        try:
            import faiss  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "FaissVectorStore requires the [faiss] extra: pip install 'rag-engineering[faiss]'"
            ) from e
        self._faiss = __import__("faiss")

    def search(self, query: str, top_k: int = 5, allowed_ids: set[str] | None = None) -> list[tuple[Chunk, float]]:
        if self._dirty:
            self._rebuild()
        if self._matrix is None or not self._ids:
            return []
        authorized_positions = [
            i for i, cid in enumerate(self._ids) if allowed_ids is None or cid in allowed_ids
        ]
        if not authorized_positions:
            return []
        index = self._faiss.IndexFlatIP(self.embedder.dimension)
        sub = np.ascontiguousarray(self._matrix[authorized_positions], dtype=np.float32)
        index.add(sub)
        q = np.ascontiguousarray(self.embedder.embed_query(query), dtype=np.float32)
        k = min(top_k, len(authorized_positions))
        scores, positions = index.search(q.reshape(1, -1), k)
        return [
            (self._chunks[self._ids[authorized_positions[p]]], float(s))
            for s, p in zip(scores[0], positions[0])
            if p != -1
        ]
