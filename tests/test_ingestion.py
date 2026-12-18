"""Integration tests for the ingestion pipeline (F8 remediation).

Covers: idempotent re-ingestion, incremental updates, deletion sync across both
index branches, persistence across restarts, and provenance preservation for
duplicate content from distinct sources.
"""

from __future__ import annotations

import pytest

from rag_engineering.embeddings import HashEmbedder
from rag_engineering.ingestion import IngestionPipeline
from rag_engineering.retrieval import BM25Retriever
from rag_engineering.schemas import AccessLevel
from rag_engineering.stores import InMemoryVectorStore

DOC = (
    "# Retrieval Guide\n\n"
    "Vector search finds nearest neighbors in embedding space. "
    "BM25 ranks documents by term frequency and inverse document frequency. "
    "Hybrid retrieval fuses lexical and dense results with reciprocal rank fusion. "
    "Reranking with cross encoders improves precision on the final candidates. "
)


def make_pipeline(tmp_path) -> tuple[IngestionPipeline, InMemoryVectorStore]:
    store = InMemoryVectorStore(HashEmbedder(dimension=64))
    lexical = BM25Retriever()
    pipeline = IngestionPipeline(
        store=store, lexical=lexical, state_path=tmp_path / "ingestion_state.json"
    )
    return pipeline, store


class TestBasics:
    def test_ingest_and_retrieve(self, tmp_path):
        p, store = make_pipeline(tmp_path)
        report = p.ingest_text("docs/retrieval.md", DOC)
        assert report.chunks_added > 0
        assert p.document_count() == 1
        hits = store.search("reciprocal rank fusion hybrid")
        assert hits

    def test_metadata_carried(self, tmp_path):
        p, store = make_pipeline(tmp_path)
        p.ingest_text("docs/hr.md", "Confidential salary bands for 2026", tenant="hr", access_level=AccessLevel.CONFIDENTIAL)
        hits = store.search("salary bands")
        assert hits[0][0].metadata.tenant == "hr"
        assert hits[0][0].metadata.access_level == AccessLevel.CONFIDENTIAL
        assert hits[0][0].metadata.source_type.value == "markdown"

    def test_normalization_applied(self, tmp_path):
        p, store = make_pipeline(tmp_path)
        p.ingest_text("docs/messy.txt", "Accept all cookies\n\n\n\n\nReal   content  here\nSkip to main content")
        hits = store.search("real content")
        assert hits
        assert "cookies" not in hits[0][0].content.lower()


class TestIdempotencyAndUpdates:
    def test_reingest_same_content_is_noop(self, tmp_path):
        p, store = make_pipeline(tmp_path)
        r1 = p.ingest_text("docs/a.md", DOC)
        before = store.count()
        r2 = p.ingest_text("docs/a.md", DOC)
        assert r2.skipped_unchanged
        assert r2.total_changes == 0
        assert store.count() == before  # no duplicate chunks
        assert p.document_count() == 1

    def test_update_replaces_old_chunks(self, tmp_path):
        p, store = make_pipeline(tmp_path)
        p.ingest_text("docs/a.md", DOC)
        old_count = store.count()
        r2 = p.ingest_text("docs/a.md", DOC + "\nNew section about quantization and IVF indexes.")
        assert r2.chunks_updated > 0
        assert r2.chunks_deleted == old_count  # stale chunks removed
        # old content replaced, not duplicated
        assert store.count() == r2.chunks_updated
        # new content is retrievable, and version bumped
        hits = store.search("quantization IVF")
        assert hits and hits[0][0].metadata.version == 2

    def test_state_persists_across_restart(self, tmp_path):
        p, _ = make_pipeline(tmp_path)
        p.ingest_text("docs/a.md", DOC)
        # simulate a restart: same state file, fresh store (warm-up in prod)
        store2 = InMemoryVectorStore(HashEmbedder(dimension=64))
        lexical2 = BM25Retriever()
        p2 = IngestionPipeline(store=store2, lexical=lexical2, state_path=tmp_path / "ingestion_state.json")
        assert p2.document_count() == 1
        # re-ingesting after restart is still a no-op (state knows the content)
        r = p2.ingest_text("docs/a.md", DOC)
        assert r.skipped_unchanged


class TestDeletion:
    def test_delete_removes_from_both_branches(self, tmp_path):
        p, store = make_pipeline(tmp_path)
        p.ingest_text("docs/a.md", DOC)
        n = p.delete_document("docs/a.md")
        assert n > 0
        assert store.count() == 0
        assert p.lexical.retrieve("reciprocal rank fusion") == []
        assert p.document_count() == 0

    def test_delete_unknown_source_is_zero(self, tmp_path):
        p, _ = make_pipeline(tmp_path)
        assert p.delete_document("docs/never-ingested.md") == 0

    def test_delete_persists(self, tmp_path):
        p, _ = make_pipeline(tmp_path)
        p.ingest_text("docs/a.md", DOC)
        p.delete_document("docs/a.md")
        store2 = InMemoryVectorStore(HashEmbedder(dimension=64))
        p2 = IngestionPipeline(store=store2, lexical=BM25Retriever(), state_path=tmp_path / "ingestion_state.json")
        assert p2.document_count() == 0


class TestDuplicateProvenance:
    def test_same_content_different_sources_both_kept(self, tmp_path):
        """F8: duplicate content must not erase distinct source provenance."""
        p, store = make_pipeline(tmp_path)
        p.ingest_text("docs/original.md", "Identical body text about topic X", tenant="team-a")
        r2 = p.ingest_text("mirror/copy.md", "Identical body text about topic X", tenant="team-b")
        assert r2.duplicate_of is not None  # flagged
        assert r2.chunks_added > 0  # but still ingested under its own source
        assert p.document_count() == 2
        # both sources are separately retrievable with their own tenant metadata
        hits = store.search("identical body text topic")
        tenants = {h[0].metadata.tenant for h in hits}
        assert tenants == {"team-a", "team-b"}

    def test_confidential_duplicate_respects_tenants(self, tmp_path):
        """Same text, one public one confidential: retrieval must distinguish."""
        p, store = make_pipeline(tmp_path)
        p.ingest_text("pub/news.md", "Launch date is March 5", tenant="acme", access_level=AccessLevel.PUBLIC)
        p.ingest_text("priv/news.md", "Launch date is March 5", tenant="acme", access_level=AccessLevel.CONFIDENTIAL)
        hits = store.search("launch date March")
        assert {h[0].metadata.access_level for h in hits} == {AccessLevel.PUBLIC, AccessLevel.CONFIDENTIAL}
        # the security layer can now filter by access level per chunk


class TestChunkStrategies:
    @pytest.mark.parametrize("strategy", ["fixed", "token", "sentence", "recursive", "semantic"])
    def test_pipeline_runs_with_every_strategy(self, tmp_path, strategy):
        store = InMemoryVectorStore(HashEmbedder(dimension=64))
        p = IngestionPipeline(
            store=store,
            lexical=BM25Retriever(),
            state_path=tmp_path / "state.json",
            chunk_strategy=strategy,
        )
        r = p.ingest_text("docs/a.md", DOC)
        assert r.total_changes > 0
