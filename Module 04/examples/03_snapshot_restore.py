"""Module 04 example: snapshot, mutate, restore — point-in-time recovery."""
from __future__ import annotations
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rag_engineering.embeddings import HashEmbedder
from rag_engineering.schemas import Chunk, DocumentMetadata
from rag_engineering.stores import PersistentVectorStore

def mk(i, text): return Chunk(id=f"s-{i}", document_id="d", content=text, index=i,
                              metadata=DocumentMetadata(source=f"s/{i}.md"))

with tempfile.TemporaryDirectory() as td:
    store = PersistentVectorStore(Path(td) / "store.json", HashEmbedder(64))
    store.upsert([mk(i, f"durable fact number {i}") for i in range(5)])
    snap = store.snapshot(Path(td) / "snap.json")
    store.upsert([mk(9, "post-snapshot write")]); store.delete(["s-0"])
    print(f"after mutations: count={store.count()}")
    store.restore(snap)
    print(f"after restore:   count={store.count()}, s-0 back={bool(store.search('fact number 0'))}")
    print("point-in-time recovery: the snapshot is an immutable copy; restore rolls the index back.")
