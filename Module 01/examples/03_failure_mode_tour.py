"""Module 01 example: the four failure modes, each triggered on purpose."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rag_engineering.generation import RagPipeline
from rag_engineering.retrieval import build_retrievers
from rag_engineering.schemas import AnswerStatus, Chunk, DocumentMetadata

corpus = [Chunk(id=f"c{i}", document_id="d", content=t, index=i,
        metadata=DocumentMetadata(source=f"s/{i}.md")) for i, t in enumerate([
    "The capital of France is Paris.",
    "The speed of light is 299792458 meters per second.",
    "Photosynthesis converts sunlight into chemical energy.",
    "Cache TTLs are 300 seconds for search and 86400 for CDN assets."])]
r = build_retrievers(corpus)
pipe = RagPipeline(retriever=r["hybrid"], top_k=3)
cases = [
    ("retrieval miss (corpus lacks it)", "What is the capital of Japan?"),
    ("distractor confusion (two TTLs)", "What is the CDN cache TTL?"),
    ("clean answer (control)", "What is the speed of light?"),
]
for label, q in cases:
    res = pipe.run(q)
    print(f"{label}: {res.status.value} :: {(res.answer or '(abstained)')[:70]}")
print("\nFailure modes are reproducible inputs, not mysteries — feed them to the eval set.")
