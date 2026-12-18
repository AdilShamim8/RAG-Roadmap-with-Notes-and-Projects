"""Five-strategy retrieval comparison on the bundled dataset. Records environment.
Run:  python benchmarks/retrieval_comparison.py"""
from __future__ import annotations
import json, platform, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_engineering.data import load_corpus, load_questions
from rag_engineering.embeddings import HashEmbedder
from rag_engineering.evaluation import RetrievalEvaluator
from rag_engineering.retrieval import build_retrievers

def main() -> None:
    ds, corpus = load_questions(), load_corpus()
    retrievers = build_retrievers(corpus, HashEmbedder(dimension=256))
    rows = {}
    for name in ("bm25", "dense", "hybrid", "hybrid_rerank", "mmr"):
        r = RetrievalEvaluator(ds, ks=(1, 5)).evaluate(retrievers[name])
        rows[name] = {k: (v["mean"] if isinstance(v, dict) else v)
                      for k, v in r.items() if k not in ("failures", "n")}
        rows[name]["failures"] = len(r["failures"])
        print(name, {k: rows[name][k] for k in ("precision@5", "recall@5", "mrr", "ndcg@5")})
    out = {"environment": {"python": platform.python_version(), "numpy": np.__version__,
                           "machine": platform.machine()},
           "embedder": "HashEmbedder(256) — lexical baseline, honestly labeled",
           "dataset": f"{ds.name} v{ds.version} (50 questions)",
           "results": rows,
           "caveat": "HashEmbedder is lexical; 'dense' rows are a baseline, not neural quality. "
                     "Rerun with [local] sentence-transformers for semantic numbers."}
    Path("benchmarks/results").mkdir(exist_ok=True)
    Path("benchmarks/results/retrieval_comparison.json").write_text(json.dumps(out, indent=2))
    print("saved -> benchmarks/results/retrieval_comparison.json")

if __name__ == "__main__":
    main()
