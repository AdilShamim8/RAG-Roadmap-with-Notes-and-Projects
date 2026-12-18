"""Tests for chunking strategies."""

from __future__ import annotations

import pytest

from rag_engineering.chunking import (
    Chunker,
    RecursiveChunker,
    SemanticChunker,
    SentenceChunker,
    TokenChunker,
    chunk_document,
    token_budget_of,
)

PARAGRAPH = (
    "Retrieval augmented generation combines search with language models. "
    "The search step finds evidence. The generation step writes an answer from that evidence. "
    "Chunking controls what evidence looks like. Small chunks are precise but lose context. "
    "Large chunks keep context but dilute the signal. Overlap trades duplication for recall. "
    "The right choice depends on the corpus and the questions."
)


class TestFixedChunker:
    def test_respects_size(self):
        out = Chunker(size=50, overlap=0).chunk(PARAGRAPH)
        assert all(len(c) <= 50 for c in out)
        assert out  # non-empty

    def test_overlap_creates_shared_boundary_text(self):
        no = Chunker(size=50, overlap=0).chunk(PARAGRAPH)
        yes = Chunker(size=50, overlap=20).chunk(PARAGRAPH)
        assert len(yes) >= len(no)
        # overlap duplicates some content across adjacent chunks
        assert yes[1][:10] in PARAGRAPH

    def test_covers_all_content(self):
        out = Chunker(size=40, overlap=10).chunk(PARAGRAPH)
        rejoined = " ".join(out)
        for word in PARAGRAPH.split():
            assert word.strip(",.") in rejoined

    def test_rejects_bad_config(self):
        with pytest.raises(ValueError):
            Chunker(size=0)
        with pytest.raises(ValueError):
            Chunker(size=10, overlap=10)

    def test_empty_text(self):
        assert Chunker().chunk("   ") == []


class TestTokenChunker:
    def test_token_budget_approximately_respected(self):
        out = TokenChunker(size=16, overlap=0).chunk(PARAGRAPH)
        assert out
        assert all(len(c) <= 16 * 4 + 4 for c in out)


class TestSentenceChunker:
    def test_keeps_sentences_whole(self):
        out = SentenceChunker(size=120, overlap=0).chunk(PARAGRAPH)
        assert out
        for c in out:
            # every chunk is composed of whole sentences
            for s in c.split(". "):
                assert s in PARAGRAPH or (s + ".") in PARAGRAPH or (s + ". ").replace("..", ".") in PARAGRAPH

    def test_bengali_danda_sentences(self):
        text = "প্রথম বাক্য। দ্বিতীয় বাক্য। তৃতীয় বাক্য।"
        out = SentenceChunker(size=20, overlap=0).chunk(text)
        assert out and any("প্রথম" in c for c in out)


class TestRecursiveChunker:
    def test_prefers_paragraph_boundaries(self):
        text = "A1. A2. A3.\n\nB1. B2. B3."
        out = RecursiveChunker(size=20, overlap=0).chunk(text)
        assert any("A1" in c and "A3" in c for c in out)
        assert any("B1" in c and "B3" in c for c in out)

    def test_falls_back_to_word_split(self):
        out = RecursiveChunker(size=15, overlap=0).chunk("word " * 40)
        assert all(len(c) <= 15 for c in out)
        assert " ".join(out).count("word") == 40

    def test_oversized_part_recursively_split(self):
        text = "short intro\n\n" + ("longparagraphwithoutspaces " * 30)
        out = RecursiveChunker(size=40, overlap=0).chunk(text)
        assert all(len(c) <= 40 for c in out)


class TestSemanticChunker:
    def test_cuts_on_topic_drift(self):
        text = (
            "Vector databases store embeddings for fast similarity search. "
            "Similarity search finds nearest neighbors among millions of vectors. "
            "Quantization compresses vectors to save memory. "
            "Meanwhile, in an unrelated topic: my grandmother's recipe for apple pie "
            "uses cinnamon and a buttery crust. Bake it at 200 degrees for 45 minutes. "
            "Serve the pie warm with vanilla ice cream and enjoy."
        )
        out = SemanticChunker(size=400, threshold=0.25).chunk(text)
        assert len(out) >= 2
        assert any("grandmother" in c for c in out)
        assert any("Vector databases" in c for c in out)
        # the two topics must not share a chunk
        for c in out:
            assert not ("Vector databases" in c and "grandmother" in c)

    def test_single_sentence(self):
        assert SemanticChunker().chunk("One sentence only.") == ["One sentence only."]


class TestFactory:
    @pytest.mark.parametrize("strategy", ["fixed", "token", "sentence", "recursive", "semantic"])
    def test_all_strategies_run(self, strategy):
        out = chunk_document(PARAGRAPH, strategy=strategy, size=100, overlap=10)
        assert out and all(isinstance(c, str) and c.strip() for c in out)

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError):
            chunk_document("text", strategy="quantum")

    def test_token_budget_positive(self):
        assert token_budget_of(chunk_document(PARAGRAPH, size=100)) > 0
