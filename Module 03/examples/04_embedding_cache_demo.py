"""Module 03 example: embedding cache hit/miss economics. Run me."""
from __future__ import annotations
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rag_engineering.embeddings import CachedEmbedder, HashEmbedder

def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        cached = CachedEmbedder(HashEmbedder(dimension=64), td)
        texts = [f"document number {i} about retrieval" for i in range(20)]
        cached.embed_documents(texts)                 # all misses
        print(f"first pass:  hits={cached.hits} misses={cached.misses}")
        cached.embed_documents(texts)                 # all hits
        print(f"second pass: hits={cached.hits} misses={cached.misses}")
        fresh = CachedEmbedder(HashEmbedder(dimension=64), td)   # "restart"
        fresh.embed_query("document number 7 about retrieval")
        print(f"new process: hits={fresh.hits} misses={fresh.misses} (disk cache survives)")
        other = CachedEmbedder(HashEmbedder(dimension=128), td)
        other.embed_query("document number 7 about retrieval")
        print(f"other model: hits={other.hits} misses={other.misses} (key includes dimension)")
if __name__ == "__main__":
    main()
