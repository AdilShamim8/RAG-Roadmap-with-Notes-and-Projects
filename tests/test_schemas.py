"""Tests for rag_engineering.schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_engineering.schemas import (
    AccessLevel,
    AnswerStatus,
    Chunk,
    Citation,
    Document,
    DocumentMetadata,
    IngestionReport,
    RetrievedChunk,
    utc_now_iso,
)


def make_metadata(**overrides):
    base = dict(source="docs/guide.md", title="Guide")
    base.update(overrides)
    return DocumentMetadata(**base)


class TestDocumentMetadata:
    def test_defaults(self):
        m = make_metadata()
        assert m.tenant == "public"
        assert m.access_level == AccessLevel.PUBLIC
        assert m.version == 1
        assert m.ingested_at  # auto-populated, ISO format with UTC offset
        assert "+" in m.ingested_at or m.ingested_at.endswith("Z")

    def test_tenant_normalized_to_slug(self):
        m = make_metadata(tenant="  Acme-Corp ")
        assert m.tenant == "acme-corp"

    def test_empty_tenant_rejected(self):
        with pytest.raises(ValidationError):
            make_metadata(tenant="   ")

    def test_access_level_rank_orders_restriction(self):
        assert AccessLevel.PUBLIC.rank < AccessLevel.RESTRICTED.rank
        assert AccessLevel.INTERNAL.rank < AccessLevel.CONFIDENTIAL.rank


class TestDocument:
    def test_rejects_empty_content(self):
        with pytest.raises(ValidationError):
            Document(id="d1", content="   ", metadata=make_metadata())

    def test_roundtrip(self):
        d = Document(id="d1", content="hello world", metadata=make_metadata())
        assert d.content == "hello world"
        assert d.metadata.source == "docs/guide.md"


class TestChunk:
    def test_valid_chunk(self):
        c = Chunk(
            id="c1",
            document_id="d1",
            content=" a slice of text ",
            index=3,
            metadata=make_metadata(),
        )
        assert c.index == 3

    def test_negative_index_rejected(self):
        with pytest.raises(ValidationError):
            Chunk(id="c1", document_id="d1", content="text", index=-1, metadata=make_metadata())

    def test_blank_content_rejected(self):
        with pytest.raises(ValidationError):
            Chunk(id="c1", document_id="d1", content="\n\t", index=0, metadata=make_metadata())


class TestCitationAndResults:
    def test_citation_optional_fields(self):
        c = Citation(document_id="d", chunk_id="c", source="s")
        assert c.title is None and c.quote is None

    def test_retrieved_chunk_defaults(self):
        rc = RetrievedChunk(
            chunk=Chunk(
                id="c", document_id="d", content="x", index=0, metadata=make_metadata()
            ),
            score=0.5,
            strategy="bm25",
        )
        assert rc.rank is None

    def test_ingestion_report_totals(self):
        r = IngestionReport(
            document_id="d", source="s", chunks_added=3, chunks_updated=2, chunks_deleted=1
        )
        assert r.total_changes == 6
        assert not r.skipped_unchanged

    def test_answer_status_values(self):
        assert {s.value for s in AnswerStatus} == {"answered", "abstained", "error"}


def test_utc_now_iso_is_utc():
    ts = utc_now_iso()
    assert ts.endswith("+00:00") or ts.endswith("Z")
