"""Module 08 example: deterministic baseline vs bounded agent on the dataset (bake-off)."""
from __future__ import annotations
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rag_engineering.data import load_corpus, load_questions
from rag_engineering.embeddings import HashEmbedder
from rag_engineering.generation import ExtractiveProvider, RagPipeline
from rag_engineering.retrieval import build_retrievers
sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
agent_mod = import_module("01_bounded_agentic_rag")

def main() -> None:
    corpus, ds = load_corpus(), load_questions()
    r = build_retrievers(corpus, HashEmbedder(dimension=256))
    pipe = RagPipeline(retriever=r["hybrid"], provider=ExtractiveProvider(min_relevance=0.12))
    t0, det_answered = time.perf_counter(), 0
    for q in ds.questions:
        if pipe.run(q.question).status.value == "answered":
            det_answered += 1
    det_ms = (time.perf_counter() - t0) / len(ds.questions) * 1000
    t0, ag_answered, ag_steps = time.perf_counter(), 0, 0
    for q in ds.questions:
        st = agent_mod.run_workflow(q.question, r)
        ag_steps += st.retrievals_used
        if any("ANSWER (answered)" in t for t in st.trace):
            ag_answered += 1
    ag_ms = (time.perf_counter() - t0) / len(ds.questions) * 1000
    n = len(ds.questions)
    print(f"deterministic: answered {det_answered}/{n}, {det_ms:.2f} ms/query")
    print(f"bounded agent: answered {ag_answered}/{n}, {ag_steps} total steps, {ag_ms:.2f} ms/query")
    verdict = "agent pays for itself" if ag_answered > det_answered else "agent adds cost without quality gain here"
    print(f"verdict on THIS dataset+embedder: {verdict}")
if __name__ == "__main__":
    main()
