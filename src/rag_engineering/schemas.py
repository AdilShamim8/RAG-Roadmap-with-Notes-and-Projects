"""Typed data models shared by ingestion, indexing, retrieval and evaluation.

These Pydantic models are the contract between pipeline stages. Keeping them in
one place means every module and project speaks the same language instead of
carrying incompatible dict shapes.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def utc_now_iso() -> str:
    """UTC timestamp in ISO-8601; never uses local time so logs sort correctly."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AccessLevel(str, Enum):
    """Document confidentiality tiers. Higher value = more restricted."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"

    @property
    def rank(self) -> int:
        return list(AccessLevel).index(self)


class SourceType(str, Enum):
    PDF = "pdf"
    HTML = "html"
    TEXT = "text"
    MARKDOWN = "markdown"
    JSON = "json"
    CSV = "csv"
    DOCX = "docx"


class DocumentMetadata(BaseModel):
    """Provenance and access metadata attached to every document and chunk."""

    source: str = Field(description="Origin path or URL of the document")
    source_type: SourceType = SourceType.TEXT
    title: str | None = None
    author: str | None = None
    tenant: str = Field(default="public", description="Owning tenant (isolation boundary)")
    access_level: AccessLevel = AccessLevel.PUBLIC
    language: str = "en"
    version: int = 1
    page: int | None = None
    ingested_at: str = Field(default_factory=utc_now_iso)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tenant")
    @classmethod
    def _tenant_slug(cls, v: str) -> str:
        v = v.strip().lower()
        if not v:
            raise ValueError("tenant must be a non-empty identifier")
        return v


class Document(BaseModel):
    """A single ingested document (pre-chunking)."""

    id: str = Field(description="Stable content-derived document id")
    content: str
    metadata: DocumentMetadata

    @field_validator("content")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("document content must be non-empty")
        return v


class Chunk(BaseModel):
    """A retrievable unit: a slice of a Document with stable identity."""

    id: str = Field(description="Stable content-derived chunk id (doc + position + hash)")
    document_id: str
    content: str
    index: int = Field(ge=0, description="Position of this chunk within its document")
    metadata: DocumentMetadata

    @field_validator("content")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("chunk content must be non-empty")
        return v


class RetrievedChunk(BaseModel):
    """A chunk plus retrieval scores, produced by retrieval strategies."""

    chunk: Chunk
    score: float
    strategy: str = Field(description="Which retriever produced this result")
    rank: int | None = None


class Citation(BaseModel):
    """A verifiable reference from an answer back to evidence."""

    document_id: str
    chunk_id: str
    source: str
    title: str | None = None
    page: int | None = None
    quote: str | None = Field(default=None, description="Verbatim supporting span, if any")


class AnswerStatus(str, Enum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"
    ERROR = "error"


class GenerationRequest(BaseModel):
    query: str
    top_k: int = 5
    strategy: Literal["keyword", "bm25", "dense", "hybrid", "hybrid_rerank"] = "hybrid"
    tenant: str = "public"


class GenerationResult(BaseModel):
    """The complete, auditable outcome of one RAG request."""

    request_id: str
    status: AnswerStatus
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)


class IngestionReport(BaseModel):
    """What happened during one ingestion run — the basis for idempotency checks."""

    document_id: str
    source: str
    chunks_added: int = 0
    chunks_updated: int = 0
    chunks_deleted: int = 0
    skipped_unchanged: bool = False
    duplicate_of: str | None = Field(
        default=None,
        description="Document id of identical content already ingested (provenance preserved)",
    )
    duration_ms: float = 0.0

    @property
    def total_changes(self) -> int:
        return self.chunks_added + self.chunks_updated + self.chunks_deleted


def monotonic_ms(start: float) -> float:
    """Elapsed milliseconds since a time.perf_counter() start (for latency fields)."""
    return round((time.perf_counter() - start) * 1000.0, 3)
