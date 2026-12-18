"""Module 09 example: run the evaluation suite on all strategies.

Run:  python "Module 09/examples/01_evaluation_suite.py"
Loads the bundled dataset (50 questions / 50 chunks), evaluates every retrieval
strategy, writes JSON + CSV results, and prints a failure-category report.
This is the separately-runnable evaluation suite the audit asked for (F4).
"""
from __future__ import annotations
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rag_engineering.data import load_corpus, load_questions
from rag_engineering.embeddings import HashEmbedder
from rag_engineering.evaluation import RetrievalEvaluator, results_to_csv, save_results
from rag_engineering.retrieval import build_retrievers

def main() -> None:
    dataset, corpus = load_questions(), load_corpus()
    retrievers = build_retrievers(corpus, HashEmbedder(dimension=256))
    out = Path(tempfile.gettempdir()) / "m09_eval"
    out.mkdir(exist_ok=True)
    print("=" * 74)
    print("MODULE 09 — evaluation suite (deterministic, no LLM, no API keys)")
    print("=" * 74)
    print(f"dataset: {dataset.name} v{dataset.version} | {len(dataset.questions)} questions\n")
    summary = {}
    for name in ("bm25", "dense", "hybrid", "hybrid_rerank", "mmr"):
        results = RetrievalEvaluator(dataset, ks=(1, 5)).evaluate(retrievers[name])
        save_results(results, out / f"{name}.json")
        results_to_csv(results, out / f"{name}.csv")
        summary[name] = results
        fails = len(results["failures"])
        print(f"{name:<15} P@5={results['precision@5']['mean']:.3f} R@5={results['recall@5']['mean']:.3f} "
              f"MRR={results['mrr']['mean']:.3f} p95ms={results['latency_ms']['p95']:.2f} failures={fails}")
    print(f"\nresults written to: {out}/ (*.json aggregate + failures, *.csv flat)")
    best = max(summary, key=lambda k: summary[k]["mrr"]["mean"])
    print(f"best MRR on this dataset+embedder: {best}")
    print("\nCategory cuts (where hybrid loses) — rerun with category filters to see")
    print("which question types fail; the runner reports every zero-hit question.")

if __name__ == "__main__":
    main()
