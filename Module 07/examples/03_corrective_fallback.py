"""Module 07 example: corrective RAG fallback pattern without web search (privacy-safe)."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rag_engineering.generation import RagPipeline
from rag_engineering.retrieval import build_retrievers
from rag_engineering.schemas import Chunk, DocumentMetadata

corpus = [Chunk(id=f"c{i}", document_id="d", content=t, index=i,
        metadata=DocumentMetadata(source=f"s/{i}.md")) for i, t in enumerate([
    "Refunds are processed within 14 business days.",
    "Premium members get priority support with a 2-hour response SLA."])]
r = build_retrievers(corpus)
pipe = RagPipeline(retriever=r["hybrid"])

def graded_pipeline(q: str) -> str:
    res = pipe.run(q)
    if res.status.value == "answered":
        return "ANSWER (evidence graded sufficient)"
    # corrective branch: rewrite once, then abstain — web search OFF by default
    res2 = pipe.run(" ".join(q.lower().split()[:4]))
    if res2.status.value == "answered":
        return "ANSWER after rewrite"
    return "ABSTAIN (no external fallback enabled by design)"

for q in ["What is the refund window?", "Do you ship to Mars?"]:
    print(f"{q!r} -> {graded_pipeline(q)}")
print("\nWeb search stays disabled: sending user queries to external services is an explicit")
print("deployment decision, never a silent default (see docs/architecture/security.md).")
