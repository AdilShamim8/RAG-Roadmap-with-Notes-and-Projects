# Module 05 — Deep-Dive Notes: Core Retrieval Engineering

> Overview in the README; this is the measurable-engineering view. Runnable: `examples/01_retrieval_strategies.py`; full benchmark: `benchmarks/retrieval_comparison.py`.

## 1. Learning objective

Implement TF-IDF, BM25, dense retrieval, RRF fusion, and MMR from scratch (you already have, in `src/rag_engineering/`), and — more importantly — *measure* them with precision/recall/MRR/nDCG so that strategy choices are data, not taste.

## 2. The scoring ladder, from TF to BM25

Each rung fixes a specific pathology:

| Rung | Formula idea | Pathology fixed |
|---|---|---|
| Raw TF | count(term, doc) | none — repeat-spam wins |
| TF-IDF | tf × log(N/df) | common words dominate |
| BM25 | saturating tf, length-normalized | long docs win by being long; 10 mentions ≠ 10× relevant |

BM25's two dials (from Robertson & Zaragoza): **k1** ≈ 1.5 controls how fast term-frequency saturates; **b** ≈ 0.75 controls how strongly document length is punished. Both are hand-verified in `tests/test_lexicon.py` — including the exact value `ln(2)` for a two-document example. If you cannot reproduce a metric by hand, you don't own it yet.

## 3. Fusion: RRF, and why ranks beat scores

Dense similarity (0..1 cosine) and BM25 (unbounded, corpus-dependent) live on incomparable scales. Normalizing them is fragile (score distributions shift per query). **Reciprocal Rank Fusion** sidesteps the problem entirely:

```
RRF(d) = Σ_lists 1 / (k + rank_list(d)),  k ≈ 60
```

Only *ranks* enter the formula, so scales never meet. A doc found by both branches at rank 1 earns 2/61; found by one branch at rank 1 only, 1/61. The hand-computed check is in `tests/test_retrieval.py` (1/61 + 1/62 exactly).

**Fusion vs reranking** — different tools:

- Fusion *merges candidate lists* cheaply before any expensive scoring.
- Reranking *re-scores candidates jointly* (cross-encoder) for final precision, at per-pair cost.

The production pattern is both: fuse to shortlist, rerank to finish (M06).

## 4. MMR: relevance with diversity

```
MMR(d) = λ·sim(q, d) − (1−λ)·max_{s∈selected} sim(d, s)
```

Select greedily: each pick balances closeness to the query against redundancy with what's already chosen. λ=1 collapses to plain relevance; λ=0 to pure diversity. When your top-5 are five paraphrases of one fact, MMR is the fix. Our implementation is tested against the λ=1 ≡ dense-ordering equivalence.

## 5. Measured comparison (this machine, this dataset)

From `examples/01` (HashEmbedder — a lexical baseline, honestly labeled):

| strategy | P@5 | R@5 | MRR | nDCG@5 | ms |
|---|---|---|---|---|---|
| bm25 | 0.196 | 0.920 | 0.852 | 0.869 | 0.30 |
| dense(hash) | 0.136 | 0.660 | 0.497 | 0.536 | 0.12 |
| hybrid | 0.172 | 0.810 | 0.680 | 0.712 | 0.44 |
| hybrid_rerank | 0.192 | 0.900 | 0.745 | 0.783 | 0.67 |

Read it honestly: with a *lexical* dense branch, BM25 alone wins — hybrid helps when the two branches disagree productively, and here they largely agree. This is exactly the "more pipeline ≠ better" lesson: **each stage must pay for itself on your data**, and the harness is how you check.

## 6. Thresholds, filters, and request scoping

- **Score thresholds** prune weak evidence (feeding abstention in M01) — but absolute score cutoffs are fragile across embedders; validate per model.
- **Metadata filters** narrow the candidate space *before* scoring (tenant, doctype, date) — cheap and precise.
- **Request-scoped authorization**: filters and allow-lists arrive per request, never mutated onto shared retrievers (the F7 lesson; enforced by `tests/test_security.py`). Authorization applies to *every* branch — lexical included.

## 7. Query-dependent strategies

Not all queries deserve the same machinery: exact codes (order IDs, error numbers) → lexical-first; paraphrase-prone natural questions → dense-first; known set membership (tenant, category) → filter-first. A tiny router (M08 does this with agents) picks the lane; the measurement harness tells you whether routing pays.

## 8. Failure modes

| Symptom | Cause | Probe |
|---|---|---|
| Rare identifier unretrievable | dense blurs rare tokens | id-heavy query set → lexical wins? |
| Paraphrase questions miss | lexical-only | reworded query set → dense wins? |
| Hybrid worse than a branch | branches agree (redundancy) | compare per-question: where does fusion lose? |
| Rerank adds latency, no quality | candidates already clean | measure ΔnDCG vs Δlatency |
| Cross-tenant document appears | filter on one branch only | two-tenant regression suite |

## 9. Exercises and quiz

`exercises.md` (six, from BM25 dial-tuning to a fusion failure autopsy) and `quiz.md`.

## 10. References

- Robertson, S. & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. https://arxiv.org/abs/1912.09476
- Cormack, G. et al. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. https://dl.acm.org/doi/10.1145/1571941.1572114
- Carbonell, J. & Goldstein, J. (1998). *The Use of MMR, Diversity-Based Reranking for Reordering Documents*. SIGIR.
- BEIR benchmark: https://github.com/beir-cellar/beir — the standard zero-shot retrieval evaluation.
