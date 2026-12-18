"""Module 06 example: query transformations — expansion, multi-query, decomposition.

Run:  python "Module 06/examples/01_query_transformations.py"

Implements deterministic (no-LLM) versions of the classic query transformation
strategies so their mechanics are visible, then measures their effect on the
bundled dataset. With an LLM provider the same interfaces produce semantic
rewrites — the structure is the durable lesson.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rag_engineering.data import load_corpus, load_questions  # noqa: E402
from rag_engineering.embeddings import HashEmbedder  # noqa: E402
from rag_engineering.evaluation import RetrievalEvaluator  # noqa: E402
from rag_engineering.retrieval import BM25Retriever, HybridRetriever, DenseRetriever  # noqa: E402
from rag_engineering.stores import InMemoryVectorStore  # noqa: E402
from rag_engineering.text import STOPWORDS, tokenize  # noqa: E402


def expand_query(query: str, corpus_terms: set[str], limit: int = 3) -> str:
    """Pseudo-relevance feedback, deterministic edition.

    Retrieve with the raw query, take top terms from the top results that are
    NOT in the query, append them. Real PRF uses embeddings/tf-idf weighting;
    this version keeps the mechanics readable.
    """
    return query  # replaced below by the class-based demo


class QueryExpansionDemo:
    def __init__(self, lexical: BM25Retriever) -> None:
        self.lexical = lexical

    def expand(self, query: str, limit: int = 3) -> str:
        base = self.lexical.retrieve(query, top_k=3)
        if not base:
            return query
        q_terms = set(tokenize(query))
        extra: list[str] = []
        seen: set[str] = set()
        for rc in base:
            for t in tokenize(rc.chunk.content):
                if t not in q_terms and t not in STOPWORDS and t not in seen and len(t) > 3:
                    extra.append(t)
                    seen.add(t)
                    if len(extra) >= limit:
                        return f"{query} {' '.join(extra)}"
        return f"{query} {' '.join(extra)}" if extra else query


def main() -> None:
    corpus = load_corpus()
    dataset = load_questions()
    store = InMemoryVectorStore(HashEmbedder(dimension=256))
    store.upsert(corpus)
    dense = DenseRetriever(store=store)
    lexical = BM25Retriever()
    lexical.add_chunks(corpus)
    hybrid = HybridRetriever(dense=dense, lexical=lexical)

    print("=" * 78)
    print("MODULE 06 — query transformations: expansion, multi-query, decomposition")
    print("=" * 78)

    expansion = QueryExpansionDemo(lexical)
    sample = dataset.questions[10]  # a semantic question
    print(f"\noriginal query: {sample.question!r}")
    print(f"expanded:       {expansion.expand(sample.question)!r}")

    # --- multi-query: retrieve per variant, fuse with RRF -----------------
    from rag_engineering.retrieval import reciprocal_rank_fusion

    def multi_query(query: str, n_variants: int = 3) -> list:
        variants = [query]
        toks = [t for t in tokenize(query) if t not in STOPWORDS]
        if len(toks) >= 2:
            variants.append(" ".join(toks[: len(toks) // 2]))          # head terms
            variants.append(" ".join(toks[len(toks) // 2 :]))          # tail terms
        rankings = []
        per_variant_results = []
        for v in variants[:n_variants]:
            res = hybrid.retrieve(v, top_k=10)
            rankings.append([rc.chunk.id for rc in res])
            per_variant_results.append(res)
        fused = reciprocal_rank_fusion(rankings)
        best = sorted(fused.items(), key=lambda x: -x[1])[:10]
        lookup = {rc.chunk.id: rc for r in per_variant_results for rc in r}
        return [lookup[cid] for cid, _ in best if cid in lookup]

    print("\nmulti-query variants for the same question:")
    toks = [t for t in tokenize(sample.question) if t not in STOPWORDS]
    print(f"  v1 (full):  {sample.question!r}")
    print(f"  v2 (head):  {' '.join(toks[: len(toks) // 2])!r}")
    print(f"  v3 (tail):  {' '.join(toks[len(toks) // 2 :])!r}")

    # --- measured effect on the full dataset ------------------------------
    class ExpandedHybrid:
        name = "hybrid+expansion"

        def retrieve(self, query, top_k=5, allowed_ids=None):
            return hybrid.retrieve(expansion.expand(query), top_k=top_k, allowed_ids=allowed_ids)

    class MultiQueryHybrid:
        name = "hybrid+multiquery"

        def retrieve(self, query, top_k=5, allowed_ids=None):
            results = multi_query(query)
            return results[:top_k]

    evaluator = RetrievalEvaluator(dataset, ks=(5,))
    print(f"\n{'strategy':<22} {'R@5':>7} {'MRR':>7} {'ms':>7}")
    print("-" * 46)
    for name, strat in (("hybrid (baseline)", hybrid), ("hybrid+expansion", ExpandedHybrid()), ("hybrid+multiquery", MultiQueryHybrid())):
        r = evaluator.evaluate(strat)
        print(f"{name:<22} {r['recall@5']['mean']:>7.3f} {r['mrr']['mean']:>7.3f} {r['latency_ms']['mean']:>7.2f}")

    print("\nHonest reading: on THIS corpus the transformations may not help — the corpus")
    print("chunks are short and keyword-rich, so variants add noise. On paraphrase-heavy")
    print("or long-question corpora they help more. The lesson is the measurement harness,")
    print("plus: only keep a transformation that pays for its latency on your data.")


if __name__ == "__main__":
    main()
