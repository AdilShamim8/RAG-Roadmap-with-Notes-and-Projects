"""Ingestion pipeline: normalize -> chunk -> hash -> index, with persistent state.

Remediates audit finding F8: duplicate tracking moves from in-memory sets to a
durable state file; re-ingestion is idempotent; updates replace stale chunks;
deletion synchronizes both index branches; provenance is preserved even when
identical content arrives from two different sources (they stay separate
documents because identity binds to source, not content alone).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_document
from .ids import chunk_id, document_id
from .retrieval import BM25Retriever
from .schemas import (
    AccessLevel,
    Chunk,
    DocumentMetadata,
    Document,
    IngestionReport,
    SourceType,
)
from .stores import VectorStore
from .text import normalize_text

SOURCE_TYPE_BY_SUFFIX = {
    ".txt": SourceType.TEXT,
    ".md": SourceType.MARKDOWN,
    ".markdown": SourceType.MARKDOWN,
    ".pdf": SourceType.PDF,
    ".html": SourceType.HTML,
    ".htm": SourceType.HTML,
    ".json": SourceType.JSON,
    ".csv": SourceType.CSV,
    ".docx": SourceType.DOCX,
}


@dataclass
class IngestionState:
    """Durable record of what has been ingested — the F8 fix.

    Maps document_id -> {source, content_hash, chunk_ids, version}. Stored as
    JSON next to the index so a restart resumes exactly where it left off.
    """

    path: Path
    documents: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "IngestionState":
        path = Path(path)
        state = cls(path=path)
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            state.documents = raw.get("documents", {})
        return state

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"documents": self.documents}, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def known_content_hashes(self, exclude_doc: str | None = None) -> dict[str, str]:
        """content_hash -> document_id (for duplicate detection with provenance)."""
        return {
            rec["content_hash"]: doc_id
            for doc_id, rec in self.documents.items()
            if doc_id != exclude_doc
        }


class IngestionPipeline:
    """Documents in, indexed chunks out — persistently and idempotently."""

    def __init__(
        self,
        store: VectorStore,
        lexical: BM25Retriever,
        state_path: str | Path,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        chunk_strategy: str = "recursive",
    ) -> None:
        self.store = store
        self.lexical = lexical
        self.state = IngestionState.load(state_path)
        self.state_path = Path(state_path)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunk_strategy = chunk_strategy

    # ------------------------------------------------------------------ API
    def ingest_text(
        self,
        source: str,
        content: str,
        tenant: str = "public",
        access_level: AccessLevel = AccessLevel.PUBLIC,
        title: str | None = None,
    ) -> IngestionReport:
        """Ingest one text document. Safe to call repeatedly (idempotent)."""
        start = time.perf_counter()
        normalized = normalize_text(content)
        if not normalized:
            return IngestionReport(
                document_id="",
                source=source,
                skipped_unchanged=True,
                duration_ms=round((time.perf_counter() - start) * 1000, 3),
            )

        doc_id = document_id(source, normalized)
        import hashlib

        content_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

        # duplicate detection: identical content already ingested under a
        # *different* source? Report it but keep both (provenance preserved).
        existing = self.state.documents.get(doc_id)
        if existing and existing["content_hash"] == content_hash and existing["chunk_ids"]:
            return IngestionReport(
                document_id=doc_id,
                source=source,
                skipped_unchanged=True,
                duration_ms=round((time.perf_counter() - start) * 1000, 3),
            )
        duplicate_of = self.state.known_content_hashes(exclude_doc=doc_id).get(content_hash)

        metadata = DocumentMetadata(
            source=source,
            source_type=SOURCE_TYPE_BY_SUFFIX.get(Path(source).suffix.lower(), SourceType.TEXT),
            title=title or Path(source).stem,
            tenant=tenant,
            access_level=access_level,
            version=(existing["version"] + 1) if existing else 1,
        )

        # -- replace the old chunks if this is an update ----------------------
        removed = 0
        if existing and existing.get("chunk_ids"):
            removed = self.store.delete(existing["chunk_ids"])
            self.lexical.index.remove  # noqa: B018 (kept explicit for readability)
            for cid in existing["chunk_ids"]:
                self.lexical.index.remove(cid)
                self.lexical.chunks.pop(cid, None)

        pieces = chunk_document(
            normalized, strategy=self.chunk_strategy, size=self.chunk_size, overlap=self.chunk_overlap
        )
        chunks = [
            Chunk(
                id=chunk_id(doc_id, i, piece),
                document_id=doc_id,
                content=piece,
                index=i,
                metadata=metadata,
            )
            for i, piece in enumerate(pieces)
        ]
        self.store.upsert(chunks)
        self.lexical.add_chunks(chunks)

        self.state.documents[doc_id] = {
            "source": source,
            "content_hash": content_hash,
            "chunk_ids": [c.id for c in chunks],
            "version": metadata.version,
            "tenant": tenant,
        }
        self.state.save()

        added = len(chunks) if not existing else 0
        updated = len(chunks) if existing else 0
        return IngestionReport(
            document_id=doc_id,
            source=source,
            chunks_added=added,
            chunks_updated=updated,
            chunks_deleted=removed,
            duplicate_of=duplicate_of,
            duration_ms=round((time.perf_counter() - start) * 1000, 3),
        )

    def delete_document(self, source: str) -> int:
        """Delete a document's chunks from both index branches + state."""
        doc_id = document_id(source, "")
        rec = self.state.documents.get(doc_id)
        if not rec:
            return 0
        n = self.store.delete(rec["chunk_ids"])
        for cid in rec["chunk_ids"]:
            self.lexical.index.remove(cid)
            self.lexical.chunks.pop(cid, None)
        del self.state.documents[doc_id]
        self.state.save()
        return n

    def document_count(self) -> int:
        return len(self.state.documents)
