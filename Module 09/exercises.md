# Module 09 — Exercises

## Exercise 1 — Hand-verify every metric (25 min)
Recompute by hand: P@3, R@3, MRR, MAP, nDCG@3 for retrieved=[a,b,c,d], relevant={a,c}, relevance={a:2,c:1}. Then verify against `rag_engineering.metrics`.

## Exercise 2 — Category cuts (30 min)
Run `examples/01_evaluation_suite.py`; filter results per category (exact vs semantic vs multi-hop). Which category kills hybrid?

## Exercise 3 — Build a rubric (35 min)
Write a 5-level rubric for answer quality on the dataset's reference answers; label 10 answers by hand. Two colleagues label the same 10; compute agreement.

## Exercise 4 — Judge validation (40 min)
Implement a token-overlap judge; validate against your Exercise-3 labels: report correlation and the worst disagreements. When does the judge mislead?

## Exercise 5 — Held-out discipline (30 min)
Split the dataset 35/15 dev/held-out. Tune `min_relevance` on dev; measure once on held-out. Compare to tuning on the full set — quantify the optimism gap.

## Exercise 6 — Failure taxonomy (45 min)
Take the suite's failure list; build a taxonomy (retrieval-miss, chunk-boundary, distractor-confusion, unanswerable-mishandled, permission-filtered). Label every failure; propose one fix per top category.
