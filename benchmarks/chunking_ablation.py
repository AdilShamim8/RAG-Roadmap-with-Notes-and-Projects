"""Chunk-size/overlap ablation tied to retrieval quality. Records environment.
Run:  python benchmarks/chunking_ablation.py"""
from __future__ import annotations
import json, platform, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_engineering.data import load_corpus, load_questions
from rag_engineering.chunking import chunk_document
from rag_engineering.schemas import Chunk, DocumentMetadata

def rebuild_corpus(size: int, overlap: int) -> list[Chunk]:
    """Re-chunk each labeled passage; pieces KEEP the original chunk id so the
    dataset's qrels still match (measures granularity's effect on retrieval)."""
    chunks, i = [], 0
    for c in load_corpus():
        meta = c.metadata
        for piece in chunk_document(c.content, strategy="recursive", size=size, overlap=overlap):
            chunks.append(Chunk(id=c.id, document_id=c.document_id, content=piece, index=i, metadata=meta))
            i += 1
    return chunks

def main() -> None:
    from rag_engineering.embeddings import HashEmbedder
    from rag_engineering.evaluation import RetrievalEvaluator, EvalDataset
    from rag_engineering.retrieval import build_retrievers
    ds = load_questions()
    rows = []
    for size, overlap in [(128, 0), (256, 0), (256, 64), (512, 64), (1024, 128)]:
        chunks = rebuild_corpus(size, overlap)
        retrievers = build_retrievers(chunks, HashEmbedder(dimension=256))
        t0 = time.perf_counter()
        results = RetrievalEvaluator(ds, ks=(5,)).evaluate(retrievers["hybrid"])
        rows.append({"size": size, "overlap": overlap, "chunks": len(chunks),
                     "recall@5": results["recall@5"]["mean"], "mrr": results["mrr"]["mean"],
                     "latency_ms": results["latency_ms"]["mean"],
                     "build_ms": round((time.perf_counter() - t0) * 1000, 1)})
        print(rows[-1])
    env = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine()}
    out = {"environment": env, "embedder": "HashEmbedder(256) lexical baseline", "results": rows}
    Path("benchmarks/results").mkdir(exist_ok=True)
    Path("benchmarks/results/chunking_ablation.json").write_text(json.dumps(out, indent=2))
    print("saved -> benchmarks/results/chunking_ablation.json")

if __name__ == "__main__":
    main()
