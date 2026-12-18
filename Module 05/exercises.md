# Module 05 — Exercises

## Exercise 1 — BM25 dials (20 min)

With the 4-document corpus from `tests/test_lexicon.py`, sweep `k1 ∈ {0.5, 1.5, 3.0}` and `b ∈ {0.0, 0.75, 1.0}`. Query a term that appears 3× in one short doc and 3× in one long doc.

**Verify:** b=0 ranks them closer together; b=1 maximally punishes the long doc; k1=0.5 saturates fastest (score differences between tf=2 and tf=3 shrink). One sentence per dial: what it controls.

## Exercise 2 — Hand-compute RRF (15 min)

List A = [x, y, z]; List B = [y, x, w]. Compute RRF scores (k=60) by hand for all four docs, rank them.

**Verify:** x = 1/61+1/62, y = 1/62+1/61 → tie at top; z = 1/63, w = 1/62. Cross-check with `reciprocal_rank_fusion`.

## Exercise 3 — Score-scale fragility demo (25 min)

Build two retrievers with deliberately different score distributions (BM25 vs `HashEmbedder` cosine). Fuse (a) by min-max normalized scores, (b) by RRF. Construct a query where normalization flips the winner.

**Verify:** you can exhibit one case where score fusion and RRF disagree, and explain why (distribution shape, outlier score). This is *why* the field defaults to RRF.

## Exercise 4 — Fusion failure autopsy (30 min)

Run `examples/01_retrieval_strategies.py`. Find two questions where hybrid loses to BM25 (compare per-question hits — add a print loop). For each, inspect both branches' candidate lists.

**Verify:** a written diagnosis ("both branches missed it" vs "dense branch poisoned the fusion") for each failure. Different diagnoses imply different fixes — name them.

## Exercise 5 — Authorization under fusion (30 min)

Using `build_retrievers` on the bundled corpus with tenant metadata: query a *corp-tenant* confidential fact as (a) an unrestricted caller, (b) `allowed_ids` = public chunks only — across all five strategies.

**Verify:** zero confidential chunks in every strategy's output for (b). If any strategy leaks, you've found a bug — file it against `src/rag_engineering/retrieval.py` (the security tests say none should).

## Exercise 6 — MMR diversity audit (35 min)

Duplicate each corpus chunk with a light paraphrase (prepend "Note: "). Retrieve top-5 for three queries with `dense` and with `mmr` (λ=0.5). Count duplicate pairs in each result list.

**Verify:** a 2×3 table (strategy × query) of duplicate counts; MMR's are strictly lower. Then set λ=1.0 and confirm MMR degenerates to the dense ordering.
