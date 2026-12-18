"""Module 06 example: context budget allocation and lost-in-the-middle ordering."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rag_engineering.data import load_corpus
from rag_engineering.embeddings import HashEmbedder
from rag_engineering.generation import ContextBuilder
from rag_engineering.retrieval import build_retrievers

def main() -> None:
    r = build_retrievers(load_corpus(), HashEmbedder(dimension=256))
    results = r["hybrid"].retrieve("How does RRF fuse ranked lists?", top_k=8)
    for budget in (80, 200, 2000):
        ctx, included = ContextBuilder(max_tokens=budget).build(results)
        print(f"budget {budget:>5} tokens -> included {len(included)}/{len(results)} chunks, "
              f"ctx ~{len(ctx)//4} tokens")
        if included:
            print(f"   first evidence (strongest, edges matter): [{included[0].chunk.id}]")
    print("\nStrongest evidence leads; budget spent by rank; overflow dropped, not truncated mid-chunk.")
if __name__ == "__main__":
    main()
