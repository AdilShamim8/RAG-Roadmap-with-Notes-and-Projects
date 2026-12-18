"""Module 05 example: BM25 vs dense vs hybrid on a question set, measured.

Run:  python "Module 05/examples/01_retrieval_strategies.py"

Uses the bundled evaluation dataset (50 questions, 50 chunks) and reports
precision@5, recall@5, MRR, and latency for each strategy. The full benchmark
with more metrics lives in benchmarks/retrieval_comparison.py; this example is
the teaching-sized version.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rag_engineering.data import load_corpus, load_questions  # noqa: E402
from rag_engineering.evaluation import RetrievalEvaluator  # noqa: E402
from rag_engineering.retrieval import build_retrievers  # noqa: E402
from rag_engineering.embeddings import HashEmbedder  # noqa: E402


def main() -> None:
    dataset = load_questions()
    corpus = load_corpus()
    retrievers = build_retrievers(corpus, HashEmbedder(dimension=256))

    print("=" * 78)
    print("MODULE 05 — retrieval strategies compared on the bundled dataset")
    print("=" * 78)
    print(f"dataset: {dataset.name} v{dataset.version} | {len(dataset.questions)} questions "
          f"| {len(corpus)} chunks | embedder: HashEmbedder(256) [lexical baseline]\n")

    evaluator = RetrievalEvaluator(dataset, ks=(1, 5))
    header = f"{'strategy':<16} {'P@5':>7} {'R@5':>7} {'MRR':>7} {'nDCG@5':>8} {'lat ms':>8}"
    print(header)
    print("-" * len(header))
    for name in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        results = evaluator.evaluate(retrievers[name])
        print(
            f"{name:<16} {results['precision@5']['mean']:>7.3f} "
            f"{results['recall@5']['mean']:>7.3f} {results['mrr']['mean']:>7.3f} "
            f"{results['ndcg@5']['mean']:>8.3f} {results['latency_ms']['mean']:>8.2f}"
        )

    print("\nHonest reading of these numbers:")
    print("- The HashEmbedder is LEXICAL (hashed words), so 'dense' here ≈ another lexical")
    print("  signal — its scores are a baseline, not neural retrieval quality.")
    print("- Hybrid still differs from BM25: RRF fuses two lexical views (words + bigrams).")
    print("- To measure true semantic retrieval, rerun with the [local] extra:")
    print("      SentenceTransformerEmbedder via build_retrievers(corpus, embedder)")
    print("- Retrieval quality is a property of (embedder, corpus, questions) TOGETHER;")
    print("  no single number generalizes. The harness is the deliverable, not this row.")


if __name__ == "__main__":
    main()
