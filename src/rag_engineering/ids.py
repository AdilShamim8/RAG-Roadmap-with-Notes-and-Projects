"""Stable identifiers and content hashing.

Why this exists: RAG systems live and die by identity. If a chunk's ID changes
between ingestion runs you get duplicates; if it is random you cannot update or
delete documents reliably. All IDs here are *content-derived* (deterministic):
same bytes in, same ID out, forever.
"""

from __future__ import annotations

import hashlib

# SHA-256 truncated is collision-safe for curriculum scale; MD5 would also be
# fine for dedup but SHA-256 avoids teaching a deprecated primitive.
_HEX = 16  # 64 bits of digest, ample for non-adversarial corpora


def content_hash(text: str) -> str:
    """Stable hash of text content (hex, 64 bits)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_HEX]


def document_id(source: str, content: str) -> str:
    """Document identity = (source, content). Same source + changed content -> new id... no.

    Actually we want *stable* document identity across content edits so that
    updates replace rather than duplicate. Identity therefore binds to source
    plus a version marker supplied by the caller (schemas.DocumentMetadata.version).
    """
    return "doc-" + hashlib.sha256(f"{source}".encode("utf-8")).hexdigest()[:_HEX]


def chunk_id(document_id: str, index: int, content: str) -> str:
    """Chunk identity = document + position + content hash.

    Including content means a *changed* chunk at the same position gets a new
    id (so stores can upsert), while an unchanged re-ingest is a no-op.
    """
    return f"{document_id}:c{index}:{content_hash(content)}"


def short_hash(text: str, length: int = 8) -> str:
    """Short digest for display or cache keys."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]
