"""Tests for context construction, extractive generation, abstention, citations."""

from __future__ import annotations

import pytest

from rag_engineering.generation import ContextBuilder, ExtractiveProvider, RagPipeline
from rag_engineering.retrieval import build_retrievers
from rag_engineering.schemas import AnswerStatus, Chunk, DocumentMetadata, RetrievedChunk

CORPUS = [
    ("c-1", "Paris is the capital of France. The Seine river runs through it."),
    ("c-2", "Photosynthesis converts sunlight into chemical energy in plants."),
    ("c-3", "The Python programming language was created by Guido van Rossum in 1991."),
]


def make_chunks():
    return [
        Chunk(
            id=cid,
            document_id=f"doc-{i}",
            content=text,
            index=i,
            metadata=DocumentMetadata(source=f"src/{i}.md", title=f"Doc {i}"),
        )
        for i, (cid, text) in enumerate(CORPUS)
    ]


class TestContextBuilder:
    def test_budget_respected(self):
        builder = ContextBuilder(max_tokens=30)
        rcs = [
            RetrievedChunk(
                chunk=Chunk(
                    id=f"c-{i}",
                    document_id="d",
                    content="word " * 50,  # ~50 tokens each
                    index=i,
                    metadata=DocumentMetadata(source="s"),
                ),
                score=1.0,
                strategy="dense",
            )
            for i in range(5)
        ]
        context, included = builder.build(rcs)
        assert len(included) < 5
        assert " ".join(context.split())  # non-empty

    def test_rank_order_preserved(self):
        builder = ContextBuilder(max_tokens=10_000)
        rcs = [
            RetrievedChunk(
                chunk=Chunk(
                    id=f"c-{i}", document_id="d", content=f"chunk {i}", index=i,
                    metadata=DocumentMetadata(source="s"),
                ),
                score=float(5 - i),
                strategy="dense",
            )
            for i in range(3)
        ]
        context, included = builder.build(rcs)
        assert [rc.chunk.id for rc in included] == ["c-0", "c-1", "c-2"]

    def test_chunks_labeled_with_ids(self):
        builder = ContextBuilder()
        rcs = [
            RetrievedChunk(
                chunk=Chunk(id="xyz", document_id="d", content="content here", index=0, metadata=DocumentMetadata(source="s")),
                score=1.0,
                strategy="dense",
            )
        ]
        context, _ = builder.build(rcs)
        assert "[xyz]" in context

    def test_rejects_bad_budget(self):
        with pytest.raises(ValueError):
            ContextBuilder(max_tokens=0)


class TestExtractiveProvider:
    def make_evidence(self, cid="c-1"):
        chunk = Chunk(
            id=cid, document_id="doc-0", content=CORPUS[0][1], index=0,
            metadata=DocumentMetadata(source="src/0.md", title="Doc 0"),
        )
        return [RetrievedChunk(chunk=chunk, score=1.0, strategy="dense")]

    def test_answers_with_quote_and_citation(self):
        provider = ExtractiveProvider()
        result = provider.generate("What is the capital of France?", "", self.make_evidence())
        assert result.status == AnswerStatus.ANSWERED
        assert result.answer and "Paris" in result.answer
        assert len(result.citations) >= 1
        cite = result.citations[0]
        assert cite.chunk_id == "c-1" and cite.source == "src/0.md"
        assert cite.quote and "Paris" in cite.quote

    def test_abstains_when_no_evidence(self):
        result = ExtractiveProvider().generate("anything", "", [])
        assert result.status == AnswerStatus.ABSTAINED
        assert result.answer is None

    def test_abstains_when_evidence_irrelevant(self):
        result = ExtractiveProvider().generate("quantum entanglement", "", self.make_evidence())
        assert result.status == AnswerStatus.ABSTAINED

    def test_no_fabricated_citations_on_abstain(self):
        result = ExtractiveProvider().generate("zzz qqq", "", self.make_evidence())
        assert result.citations == []

    def test_multi_sentence_extraction(self):
        provider = ExtractiveProvider(max_sentences=2)
        text = "Bees pollinate flowers. Bees produce honey. Bees live in hives. Quantum physics is unrelated."
        chunk = Chunk(id="c", document_id="d", content=text, index=0, metadata=DocumentMetadata(source="s"))
        evidence = [RetrievedChunk(chunk=chunk, score=1.0, strategy="dense")]
        result = provider.generate("What do bees do with flowers and honey?", "", evidence)
        assert result.status == AnswerStatus.ANSWERED
        assert "pollinate" in result.answer or "honey" in result.answer
        assert "Quantum" not in result.answer


class TestRagPipeline:
    def test_end_to_end_answered(self):
        retrievers = build_retrievers(make_chunks())
        pipe = RagPipeline(retriever=retrievers["hybrid"], top_k=3)
        result = pipe.run("Who created the Python programming language?")
        assert result.status == AnswerStatus.ANSWERED
        assert "Guido van Rossum" in (result.answer or "")
        assert result.citations
        assert all(c.chunk_id.startswith("c-") for c in result.citations)
        assert result.request_id
        assert result.latency_ms >= 0

    def test_end_to_end_abstains_on_unknown_topic(self):
        retrievers = build_retrievers(make_chunks())
        pipe = RagPipeline(retriever=retrievers["hybrid"], top_k=3)
        result = pipe.run("What is the boiling point of tungsten?")
        assert result.status == AnswerStatus.ABSTAINED

    def test_authorization_flows_through_pipeline(self):
        chunks = make_chunks()
        retrievers = build_retrievers(chunks)
        pipe = RagPipeline(retriever=retrievers["hybrid"], top_k=3)
        # only allow chunk c-3 (python doc)
        result = pipe.run("Who created the Python programming language?", allowed_ids={"c-3"})
        assert result.status == AnswerStatus.ANSWERED
        # block everything
        result_none = pipe.run("Python creator", allowed_ids=set())
        assert result_none.status == AnswerStatus.ABSTAINED
