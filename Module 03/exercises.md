# Module 03 — Exercises

## Exercise 1 — Hand-compute cosine (15 min)

For **a** = (2, 1) and **b** = (1, 3): compute dot, both norms, cosine, and euclidean distance on paper. Then verify with `cosine_similarity_matrix`.

**Verify:** cosine = 7/(√5·√10) ≈ 0.9899.

## Exercise 2 — Prove normalization equivalence (15 min)

Embed three sentences with `HashEmbedder`, compute cosine similarities pairwise; then L2-normalize the matrix rows yourself and recompute as dot products.

**Verify:** the two similarity matrices agree to 1e-6. State the operational consequence in one sentence.

## Exercise 3 — Paraphrase sensitivity probe (25 min)

Take 5 sentences. For each, write 3 paraphrases (same meaning, different words) and 2 distractors (different meaning, similar words). Embed all with `HashEmbedder` and rank paraphrases vs distractors by cosine to the original.

**Verify:** record where the hash embedder fails (it is lexical!). This motivates neural embedders without hand-waving — you have measured the limitation.

## Exercise 4 — Cache correctness attack (30 min)

Using `CachedEmbedder` over `HashEmbedder(dimension=64)`: embed a text, then construct a *new* cache over `HashEmbedder(dimension=128)` sharing the same directory and embed the same text.

**Verify:** the second call is a miss (dimension is in the key), and you can explain why serving the cached 64-d vector to a 128-d retriever would be a correctness bug, not a speed-up.

## Exercise 5 — The dimension trap, quantified (35 min)

For dimensions 16, 64, 256, 1024: embed a 20-sentence corpus with `HashEmbedder(dimension=d)`, and measure how often the top-1 match for each sentence's keyword query is the sentence itself.

**Verify:** a small table of d vs accuracy. Does more capacity help a *lexical* embedder? Explain the result (hint: collisions vs separation).

## Exercise 6 — Cross-lingual boundary (40 min)

Run `examples/03_bilingual_retrieval.py`. Then flip the experiment: Bengali queries against the English corpus. Predict BM25's score before running.

**Verify:** prediction matches result. If the `[local]` extra is installed, also run the multilingual section and write two sentences on *why* the neural model crosses the gap.
