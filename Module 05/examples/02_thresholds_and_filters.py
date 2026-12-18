"""Module 05 example: score thresholds, metadata filters, and request-scoped authorization."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rag_engineering.data import load_corpus
from rag_engineering.embeddings import HashEmbedder
from rag_engineering.retrieval import build_retrievers

def main() -> None:
    corpus = load_corpus()
    r = build_retrievers(corpus, HashEmbedder(dimension=256))
    q = "What is the cache TTL for search results?"
    print("== threshold pruning (weak evidence -> abstention candidates) ==")
    for rc in r["dense"].retrieve(q, top_k=5):
        flag = "KEEP" if rc.score >= 0.15 else "prune"
        print(f"  {flag}  {rc.score:.3f}  {rc.chunk.id}")
    print("\n== metadata filter as allow-list (public tenant only) ==")
    public = {c.id for c in corpus if c.metadata.tenant == "public"}
    for rc in r["bm25"].retrieve(q, top_k=5, allowed_ids=public):
        print(f"  {rc.chunk.id} [{rc.chunk.metadata.tenant}]")
    print("\ncorp-tenant docs are absent: filtering happened INSIDE the retriever (fail-closed).")
if __name__ == "__main__":
    main()
