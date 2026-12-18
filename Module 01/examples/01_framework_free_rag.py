"""Module 01 example: a complete RAG pipeline with zero frameworks and zero API keys.

Run:  python "Module 01/examples/01_framework_free_rag.py"

Demonstrates the whole online stage end to end: corpus -> chunk -> embed ->
retrieve -> context -> answer-with-citations or abstain. The generator is
extractive and deterministic — it quotes evidence rather than generating prose.
That is a deliberate teaching simplification, clearly labeled in the output.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rag_engineering.generation import ExtractiveProvider, RagPipeline  # noqa: E402
from rag_engineering.retrieval import build_retrievers  # noqa: E402
from rag_engineering.schemas import AnswerStatus, Chunk, DocumentMetadata  # noqa: E402

CORPUS = [
    ("wiki/rag.md", "Retrieval-Augmented Generation (RAG) grounds language model answers in evidence retrieved from an external corpus. It reduces hallucination and allows citations."),
    ("wiki/offline.md", "The offline stage of RAG ingests documents: parsing, normalization, chunking, embedding, and indexing happen before any user asks a question."),
    ("wiki/online.md", "The online stage of RAG answers a query: retrieve relevant chunks, assemble a context under a token budget, and generate an answer grounded in that context."),
    ("wiki/abstain.md", "A responsible RAG system abstains when retrieval finds no sufficient evidence. Abstention is a feature: an honest 'I don't know' beats a confident invention."),
    ("wiki/cost.md", "RAG trades a small retrieval cost per query against much cheaper knowledge updates: re-indexing a document is cheaper than retraining a model."),
]

QUESTIONS = [
    "What does RAG do to reduce hallucination?",
    "What happens during the offline stage of RAG?",
    "When should a RAG system abstain from answering?",
    "Who won the 2031 cricket world cup?",  # unanswerable -> abstention
]


def main() -> None:
    chunks = [
        Chunk(
            id=f"m1-{i}",
            document_id=f"doc-{i}",
            content=text,
            index=0,
            metadata=DocumentMetadata(source=source, title=Path(source).stem),
        )
        for i, (source, text) in enumerate(CORPUS)
    ]
    retrievers = build_retrievers(chunks)
    pipeline = RagPipeline(retriever=retrievers["hybrid"], top_k=3)

    print("=" * 72)
    print("MODULE 01 — framework-free RAG (extractive demo, no API key, no LLM)")
    print("=" * 72)
    print(f"Corpus: {len(chunks)} chunks | strategy: hybrid (BM25 + dense + RRF)\n")

    for question in QUESTIONS:
        result = pipeline.run(question)
        print(f"Q: {question}")
        if result.status == AnswerStatus.ANSWERED:
            print(f"A: {result.answer}")
            for cite in result.citations:
                print(f"   [{cite.chunk_id}] {cite.source}")
        else:
            print("A: (abstained — no sufficient evidence in the corpus)")
        print(f"   status={result.status.value} latency={result.latency_ms:.2f}ms\n")

    print("Note: answers are extracted verbatim from evidence (deterministic demo).")
    print("Swapping ExtractiveProvider for an LLM provider keeps the same contract.")


if __name__ == "__main__":
    main()
