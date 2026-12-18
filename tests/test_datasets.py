"""Tests for the bundled dataset loader (questions, corpus, bilingual pairs)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_engineering.data import load_bilingual, load_corpus, load_questions
from rag_engineering.schemas import AccessLevel


class TestCoreDataset:
    def test_loads_50_questions(self):
        ds = load_questions()
        assert len(ds.questions) == 50
        assert ds.name == "rag-roadmap-core"
        assert ds.version == "1.0.0"

    def test_categories_cover_nine_types(self):
        ds = load_questions()
        cats = {q.category for q in ds.questions}
        expected = {
            "exact",
            "semantic",
            "multi-document",
            "multi-hop",
            "unanswerable",
            "contradictory",
            "distracting",
            "source-sensitive",
            "permission-isolation",
        }
        assert expected <= cats

    def test_unanswerable_questions_have_no_qrels(self):
        ds = load_questions()
        for q in ds.questions:
            if not q.answerable:
                assert q.relevant_chunk_ids == set()

    def test_loads_50_chunks_with_metadata(self):
        chunks = load_corpus()
        assert len(chunks) == 50
        tenants = {c.metadata.tenant for c in chunks}
        assert tenants == {"public", "corp", "acme"}
        assert any(c.metadata.access_level == AccessLevel.PUBLIC for c in chunks)

    def test_qrels_reference_existing_chunks(self):
        ds = load_questions()
        chunks = load_corpus()
        cids = {c.id for c in chunks}
        for q in ds.questions:
            assert q.relevant_chunk_ids <= cids, f"{q.id} references unknown chunks"

    def test_difficulty_labels_valid(self):
        ds = load_questions()
        assert {q.difficulty for q in ds.questions} <= {"easy", "medium", "hard"}

    def test_explicit_paths_work(self, tmp_path):
        src = Path(__file__).resolve().parents[1] / "datasets" / "rag-roadmap-core"
        ds = load_questions(src / "questions.json")
        assert len(ds.questions) == 50
        chunks = load_corpus(src / "corpus.json")
        assert len(chunks) == 50


class TestBilingual:
    def test_pairs_are_parallel(self):
        pairs = load_bilingual()
        assert len(pairs) >= 10
        for p in pairs:
            assert p["en"].strip() and p["bn"].strip()
            # Bengali text contains Bengali script
            assert any("\u0980" <= ch <= "\u09ff" for ch in p["bn"])

    def test_unique_ids(self):
        pairs = load_bilingual()
        ids = [p["id"] for p in pairs]
        assert len(ids) == len(set(ids))
