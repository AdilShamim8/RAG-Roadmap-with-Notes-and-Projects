# Module 06 — Exercises

## Exercise 1 — Watch PRF feed back on itself (20 min)

Using the `QueryExpansionDemo` pattern from `examples/01`: craft a query whose top-3 results are wrong (e.g., ask about "jaguar the car" in a corpus about cats). Expand, re-retrieve.

**Verify:** you can exhibit expansion *amplifying* the error (feedback loop). One paragraph: how would you detect this automatically? (Hint: agreement between variant results.)

## Exercise 2 — Variant diversity audit (25 min)

Modify `multi_query` to produce head/tail variants for 10 dataset questions. Measure lexical overlap between variants (Jaccard over tokens).

**Verify:** a table of question → variant overlaps. Correlate: did low-overlap variants produce bigger fusion gains? Write the hypothesis and the observation, even if the correlation is weak.

## Exercise 3 — Candidate-k sweep (25 min)

In the lab (or by hand on the bundled dataset): rerank over candidate_k ∈ {5, 10, 20, 40} with final top-5. Record nDCG@5 and latency.

**Verify:** the quality curve flattens while latency grows linearly. Pick the knee and defend it in two sentences.

## Exercise 4 — Parent-document retrieval (35 min)

Ingest a document where facts span 2–3 sentences. Index sentence-level chunks, but return the whole paragraph on a hit (map via `document_id` + paragraph marker in metadata).

**Verify:** for 5 questions, the returned context contains the full fact while the *matched* chunk is a single sentence. Note the token-cost difference vs paragraph-level chunking.

## Exercise 5 — Lost-in-the-middle probe (40 min)

Place the gold chunk at positions 1, 3, 5 of a 5-chunk context (fixed budget) and ask the extractive provider the question each time. (For a real LLM, repeat with your provider.)

**Verify:** position-wise correctness. With the extractive provider you'll likely see little effect (it scores sentences independently) — explain *why*, and what that teaches about which generator you use for such experiments.

## Exercise 6 — Ablation write-up (45 min)

Using `projects/03-hybrid-search/` (or the evaluator directly): run three controlled ablations — (a) chunk size 128 vs 512, (b) candidate_k 10 vs 40, (c) rerank on vs off — one variable at a time, on the bundled dataset.

**Verify:** a half-page report: setup, table of results, one conclusion per ablation, and at least one *negative* result reported honestly.
