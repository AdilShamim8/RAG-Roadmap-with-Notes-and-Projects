"""Module 03 example: bi-encoder vs cross-encoder — the speed/precision trade.

Run:  python "Module 03/examples/02_biencoder_vs_crossencoder.py"

Simulates the core economics: a bi-encoder embeds each document once
(precomputable) and each query once; a cross-encoder pays a forward pass per
(query, candidate) pair. Measures actual wall-clock on this machine with the
deterministic HashEmbedder and a toy cross-encoder, then scales the reasoning
to corpus-sized numbers.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rag_engineering.embeddings import HashEmbedder  # noqa: E402

DOCS = [
    "The library is open until midnight on weekdays.",
    "Vector embeddings capture semantic similarity between texts.",
    "The cafeteria serves lunch from noon to two.",
    "Gradient descent optimizes model weights iteratively.",
    "Parking permits must be renewed every September.",
    "Nearest neighbor search finds the closest vectors to a query.",
    "The help desk answers email within one business day.",
    "Transformers process tokens in parallel using attention.",
    "The gym closes early during summer break.",
    "Reciprocal rank fusion merges multiple ranked lists.",
]


def toy_cross_encoder_score(query: str, doc: str) -> float:
    """Stand-in for a real cross-encoder: pairwise 'forward pass'.

    Real cross-encoders run the full model per pair; this stands in with the
    same *call pattern* (one scoring call per pair) so the economics lesson
    is honest even though the compute is tiny.
    """
    time.sleep(0.001)  # simulate per-pair model latency
    from rag_engineering.text import tokenize

    q, d = set(tokenize(query)), set(tokenize(doc))
    return len(q & d) / max(len(q), 1)


def main() -> None:
    print("=" * 74)
    print("MODULE 03 — bi-encoder vs cross-encoder: measured call pattern + economics")
    print("=" * 74)
    embedder = HashEmbedder(dimension=128)

    query = "How do I find similar documents with embeddings?"

    # bi-encoder: docs embedded once (offline), query once (online)
    t0 = time.perf_counter()
    doc_matrix = embedder.embed_documents(DOCS)
    t_index = time.perf_counter() - t0
    t0 = time.perf_counter()
    q = embedder.embed_query(query)
    scores_bi = doc_matrix @ q
    t_query = time.perf_counter() - t0
    print(f"\nbi-encoder: index {len(DOCS)} docs in {t_index*1000:.2f}ms; "
          f"query in {t_query*1000:.3f}ms (one embedding + {len(DOCS)} dot products)")
    top_bi = int(np.argmax(scores_bi))
    print(f"  top result: [{top_bi}] {DOCS[top_bi][:50]}...")

    # cross-encoder: one scoring call per pair, nothing precomputable
    t0 = time.perf_counter()
    scores_x = [toy_cross_encoder_score(query, d) for d in DOCS]
    t_x = time.perf_counter() - t0
    top_x = int(np.argmax(scores_x))
    print(f"\ncross-encoder: score {len(DOCS)} pairs in {t_x*1000:.1f}ms "
          f"(~{t_x/len(DOCS)*1000:.1f}ms per pair, nothing precomputable)")
    print(f"  top result: [{top_x}] {DOCS[top_x][:50]}...")

    # economics at scale (arithmetic from the measured per-unit costs)
    print("\n--- scaling the measured pattern (arithmetic, not measurement) ---")
    n_docs, n_queries, candidates_per_query = 1_000_000, 1_000, 100
    bi_online_ms = t_query * 1000 + n_docs * 0.0001  # ANN makes per-doc cost ~0
    x_ms_per_query = (t_x / len(DOCS)) * 1000 * candidates_per_query
    print(f"corpus 1M docs, 1k queries/day, rerank top-100:")
    print(f"  bi-encoder online cost/query ~{bi_online_ms:.3f}ms (ANN search)")
    print(f"  cross-encoder cost/query      ~{x_ms_per_query:.0f}ms ({candidates_per_query} pairs)")
    print(f"  -> the standard architecture: bi-encoder to shortlist, cross-encoder to rerank")


if __name__ == "__main__":
    main()
