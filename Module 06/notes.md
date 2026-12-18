# Module 06 — Deep-Dive Notes: Advanced Retrieval and Reranking

> Overview in the README; this is the experimentalist's view. Runnable: `examples/01_query_transformations.py`; the configurable lab is `projects/03-hybrid-search/`.

## 1. Learning objective

Move beyond one-shot retrieval: transform queries before search, rerank and compress candidates after it, and manage the context budget deliberately — each technique justified by a measured ablation, not by fashion.

## 2. The advanced retrieval map

```mermaid
flowchart LR
    Q[User question] --> T{Query transformation}
    T -->|expand / multi-query / decompose| R1[Candidate generation<br/>hybrid, broad top-k]
    Q --> R1
    R1 --> RR[Cross-encoder rerank]
    RR --> C[Context selection:<br/>parent docs, compression, budget]
    C --> G[Generator]
    T -.->|HyDE| R1
```

Every arrow is optional. Every arrow costs latency. The ablation harness is how you decide.

## 3. Query transformations

- **Expansion / pseudo-relevance feedback** — retrieve with the raw query, mine terms from the top results, re-query. Deterministic version implemented in `examples/01`; helped here (+0.05 R@5) because the corpus is keyword-rich.
- **Multi-query** — generate query variants, retrieve per variant, fuse with RRF (measured +0.09 R@5 in the example). With an LLM, variants are semantic rewrites; the fusion mechanics are identical.
- **Decomposition** — split compound questions ("compare A and B") into sub-questions; retrieve per part; this is the retrieval-side prerequisite for multi-hop answers (the dataset's `multi-hop` category exists to test it).
- **HyDE** — embed a *hypothetical answer* instead of the question, closing the question↔document form gap. Risk (honest): a hallucinated hypothetical can embed farther from the truth than the question did; measure before trusting.
- **Self-querying** — let the model extract structured filters (tenant, date, doctype) from natural language, then filter *before* scoring. In this codebase the security rule applies: filters derived server-side, never caller-supplied (F7).

**Invariant across all of them:** the original question stays separate from rewritten search queries — you evaluate and cite against what the user asked, not against what you searched.

## 4. Reranking and candidate generation

Candidate generation should be high-recall and cheap (broad top-k, hybrid fusion). Reranking spends precision budget where it matters (the final 5). The economics were measured in M03's `examples/02`: per-pair cross-encoder cost × candidate count is the whole price tag — hence "rerank 20–50, not 500."

**Late interaction (ColBERT-style)** is the middle ground: precompute per-token document vectors, score token-level MaxSim against the query at query time. More precomputable than a cross-encoder, more expressive than a bi-encoder — at the price of a much larger index.

## 5. Context selection and budgeting

- **Parent-document retrieval** — match small chunks, return their larger parent for context: precision at search, context at generation. Our schemas carry `document_id` + `index` for exactly this.
- **Contextual compression** — drop irrelevant sentences from retrieved chunks before packing (our `ContextBuilder` is budget-based; compression is its natural extension).
- **Budgeting** — `ContextBuilder.build` spends tokens greedily by rank under `max_tokens`. Simple, debuggable, and it makes the cost of top-k explicit.
- **Lost-in-the-middle** — models use context edges best; put strongest evidence first (we do — rank order) and consider a second strong chunk last.

## 6. The Retrieval Experiment Lab

`projects/03-hybrid-search/` is the configurable lab the master plan asks for: embedding model, chunking strategy, retriever, candidate_k, final_k, reranker, and token budget are all knobs. Run controlled ablations — **one variable at a time** — and record both winners and losers. The lab's config file format makes experiments reproducible and comparable.

## 7. Failure modes

| Symptom | Cause | Probe |
|---|---|---|
| Expansion adds noise | top results already off-target (PRF feedback loop) | inspect expansion terms vs gold chunk |
| Multi-query slower, flat quality | variants too similar | measure pairwise variant diversity |
| Rerank reorders into worse order | reranker domain mismatch | spot-check reranker scores vs qrels |
| Context full but answer misses facts | budget spent on rank 5–10 padding | log budget allocation per rank |
| Decomposition loses the conjunction | sub-queries retrieve parts, no linker | multi-hop eval category |

## 8. Exercises and quiz

`exercises.md` (six, from a PRF feedback loop to a full ablation write-up) and `quiz.md`.

## 9. References

- Khattab, O. & Zaharia, M. (2020). *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction*. https://arxiv.org/abs/2004.12832
- Gao, L. et al. (2022). *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE). https://arxiv.org/abs/2212.10496
- Ma, X. et al. (2023). *Query Rewriting for Retrieval-Augmented Large Language Models*. https://arxiv.org/abs/2305.14283
- Liu, N. et al. (2023). *Lost in the Middle: How Language Models Use Long Contexts*. https://arxiv.org/abs/2307.03172
