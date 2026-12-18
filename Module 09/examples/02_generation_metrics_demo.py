"""Module 09 example: generation metrics on real pipeline outputs."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rag_engineering.data import load_corpus, load_questions
from rag_engineering.embeddings import HashEmbedder
from rag_engineering.generation import RagPipeline
from rag_engineering.metrics import (abstention_correctness, answer_correctness_simple,
                                     citation_validity, faithfulness_token_check)
from rag_engineering.retrieval import build_retrievers

def main() -> None:
    corpus, ds = load_corpus(), load_questions()
    r = build_retrievers(corpus, HashEmbedder(dimension=256))
    pipe = RagPipeline(retriever=r["hybrid"])
    f_sum = a_sum = c_sum = ab_sum = 0.0
    for q in ds.questions:
        res = pipe.run(q.question)
        evidence_ids = {rc.chunk.id for rc in res.retrieved}
        if res.citations:
            f_sum += faithfulness_token_check(res.answer or "", [rc.chunk.content for rc in res.retrieved])
            c_sum += citation_validity(res.citations, evidence_ids)
        if q.reference_answer and res.answer:
            a_sum += answer_correctness_simple(res.answer, q.reference_answer)
        ab_sum += abstention_correctness(res.status.value == "answered", q.answerable)
    n = len(ds.questions)
    print(f"faithfulness (token lower bound): {f_sum/n:.3f}")
    print(f"citation validity:                {c_sum/n:.3f}")
    print(f"token-overlap correctness:        {a_sum/n:.3f}")
    print(f"abstention correctness:           {ab_sum/n:.3f}")
    print("\nAll four are computed on real outputs; each has stated limits (see M09 notes §4).")
if __name__ == "__main__":
    main()
