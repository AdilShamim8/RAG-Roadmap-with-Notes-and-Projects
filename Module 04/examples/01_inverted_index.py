"""Module 04 example: build and query a miniature inverted index, then BM25 over it.

Run:  python "Module 04/examples/01_inverted_index.py"

Shows term dictionaries, posting lists, document frequency, and how search
never scans the corpus — the core data structure behind every lexical engine.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rag_engineering.lexicon import BM25, InvertedIndex  # noqa: E402

DOCS = {
    "d1": "the quick brown fox jumps over the lazy dog",
    "d2": "the lazy dog sleeps under the warm sun",
    "d3": "quick brown rabbits hop across the meadow",
    "d4": "a fox and a dog are friends forever",
}


def main() -> None:
    index = InvertedIndex()
    for did, text in DOCS.items():
        index.add(did, text)

    print("=" * 70)
    print("MODULE 04 — inside an inverted index")
    print("=" * 70)

    print(f"\ndocuments indexed: {index.doc_count} | avg length: {index.avg_doc_length():.1f} tokens")

    print("\n-- term dictionary (a few entries) --")
    for term in ["quick", "fox", "the", "rabbits"]:
        postings = index.postings_for(term)
        entry = ", ".join(f"{p.doc_id}:tf={p.term_frequency}" for p in postings) or "(empty)"
        print(f"  {term!r:<12} df={index.document_frequency(term)}  postings[{entry}]")

    print("\n-- search reads postings, never scans --")
    for q in ["quick brown", "lazy dog", "rabbits meadow"]:
        results = index.search(q)
        print(f"  query {q!r:<15} -> {results}")

    print("\n-- BM25 ranking over the same index --")
    bm = BM25(index=index)
    for q in ["quick brown animal", "dog sleeps", "fox"]:
        ranked = bm.search(q, top_k=4)
        pretty = ", ".join(f"{d}={s:.3f}" for d, s in ranked)
        print(f"  query {q!r:<20} -> {pretty}")

    print("\n-- deletion keeps the index consistent --")
    index.remove("d1")
    print(f"  after removing d1: df('fox')={index.document_frequency('fox')}, "
          f"df('the')={index.document_frequency('the')} (postings rebuilt, no tombstones needed)")

    print("\nKey idea: the term dictionary is the vocabulary; posting lists are per-term")
    print("sorted document lists. Query cost is proportional to postings length, not corpus size.")


if __name__ == "__main__":
    main()
