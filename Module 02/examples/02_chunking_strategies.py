"""Module 02 example: chunking strategies compared on real measurements.

Run:  python "Module 02/examples/02_chunking_strategies.py"

Produces an honest comparison table over a sample document: chunk count, mean
chunk size, boundary quality (do sentences stay whole?), and approximate token
budget — the same dimensions the benchmarks/ ablation measures at scale.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rag_engineering.chunking import Chunker, RecursiveChunker, SemanticChunker, SentenceChunker, TokenChunker, token_budget_of  # noqa: E402
from rag_engineering.text import basic_token_count  # noqa: E402

SAMPLE = """
# Search Systems Study Notes

An inverted index maps each term to the documents that contain it. The posting list for a term holds document ids and term frequencies. Search engines merge small segments in the background through compaction.

BM25 scores documents using term frequency, inverse document frequency, and document length normalization. The k1 parameter controls term frequency saturation. The b parameter controls length normalization strength.

Vector search embeds text into high dimensional space. Exact search compares the query against every vector. Approximate search organizes vectors into graphs or clusters so most comparisons are skipped.

HNSW builds layered proximity graphs. Upper layers carry long range links. Lower layers carry short range links. Queries descend the layers greedily. Recall is traded for latency in a tunable way.

Chunking decides what the retriever can see. Small chunks are precise but context poor. Large chunks keep context but dilute the signal. The right size depends on the corpus and the questions being asked.
""".strip()


def boundary_quality(chunks: list[str]) -> float:
    """Fraction of chunks that do NOT end mid-sentence (heuristic, honest label)."""
    if not chunks:
        return 0.0
    clean = sum(
        1
        for c in chunks
        if c.endswith((".", "!", "?", "।", ":")) or "\n" in c  # ends with punctuation or is multi-line
    )
    return clean / len(chunks)


def main() -> None:
    print("=" * 86)
    print("MODULE 02 — chunking strategy comparison (measured on one sample document)")
    print("=" * 86)
    print(f"document: {len(SAMPLE)} chars, ~{basic_token_count(SAMPLE)} tokens (chars/4 estimate)\n")

    strategies: list[tuple[str, list[str]]] = [
        ("fixed(256,ov=32)", Chunker(size=256, overlap=32).chunk(SAMPLE)),
        ("token(64,ov=8)", TokenChunker(size=64, overlap=8).chunk(SAMPLE)),
        ("sentence(256)", SentenceChunker(size=256, overlap=0).chunk(SAMPLE)),
        ("recursive(256)", RecursiveChunker(size=256, overlap=0).chunk(SAMPLE)),
        ("semantic(th=0.25)", SemanticChunker(size=400, threshold=0.25).chunk(SAMPLE)),
    ]

    header = f"{'strategy':<20} {'chunks':>6} {'mean size':>10} {'boundary%':>10} {'~tokens':>8}"
    print(header)
    print("-" * len(header))
    for name, chunks in strategies:
        sizes = [len(c) for c in chunks]
        mean = sum(sizes) / len(sizes) if sizes else 0
        print(
            f"{name:<20} {len(chunks):>6} {mean:>10.0f} {boundary_quality(chunks) * 100:>9.0f}% "
            f"{token_budget_of(chunks):>8}"
        )

    print("\nReading the table (what to expect, and why):")
    print("- fixed/token cut wherever the counter says, so boundary% is low.")
    print("- sentence/recursive end on natural boundaries most of the time.")
    print("- semantic produces topic-coherent chunks; count depends on the threshold.")
    print("\nNone of these numbers are 'the best' — the ablation in benchmarks/ ties them")
    print("to retrieval quality on a labeled question set. Chunk count alone tells you cost.")


if __name__ == "__main__":
    main()
