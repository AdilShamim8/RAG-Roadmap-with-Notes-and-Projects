# Module 03 — Deep-Dive Notes: Embeddings and Representation Learning

> Overview in the README; here is the first-principles treatment. Runnable: `examples/01_similarity_math.py`, `examples/02_biencoder_vs_crossencoder.py`, `examples/03_bilingual_retrieval.py`.

## 1. Learning objective

Explain what an embedding *is* geometrically, compute similarity by hand, reason about bi- vs cross-encoders economically, cache embeddings correctly, and know — from an experiment, not a slogan — where lexical representations stop working across languages.

## 2. What an embedding actually is

An embedding model is a function `f(text) → R^d` trained so that **semantic similarity becomes proximity**. "Similar" is defined by the training data and objective (contrastive learning on question/answer pairs, paraphrases, citations…), which is why two models' spaces are incomparable — there is no meaning to "0.7 similarity" except *within one model's space*.

Sparse vs dense in one table:

| | Sparse (lexical) | Dense (neural) |
|---|---|---|
| Example | inverted index, BM25 vectors | MiniLM, E5, BGE |
| Dimensions | vocabulary-sized, mostly zero | 100–1000, all nonzero |
| Matches | exact/shared tokens | paraphrase, rewording |
| Fails on | synonyms, morphology, cross-language | rare identifiers, exact codes |
| Precomputable | yes | yes |

Hybrid retrieval (M05) exists because the failure columns are disjoint.

## 3. The similarity math (all of it)

For vectors **a**, **b**: dot = a·b, cosine = a·b/(|a||b|), euclidean = |a−b|.

Three facts worth internalizing (all verified by hand in `examples/01`):

1. **Cosine ignores magnitude.** `[1,0]` and `[10,0]` are cosine-identical (1.0) but euclidean-distant (9). If a longer document merely scales its vector, cosine keeps ranking it by direction.
2. **After L2 normalization, dot product ≡ cosine.** That is why our stores normalize at index time: ranking then reduces to a single matrix multiply, the fastest operation we have.
3. **Euclidean and cosine order differently when magnatures vary.** If your store uses L2 distance on unnormalized vectors, long documents get systematically punished — a silent ranking bias.

## 4. Bi-encoders vs cross-encoders (the economics)

- **Bi-encoder**: embed query and documents *separately*. Document vectors precompute at index time; a query is one embedding + cheap comparisons. Scales to millions.
- **Cross-encoder**: score each (query, document) *pair* jointly. Nothing precomputes; every candidate costs a forward pass. More accurate — it sees token-level interactions — and priced accordingly.

`examples/02` measures the call pattern and then scales it: 1M docs, 100 candidates reranked per query. The result is the standard production architecture — **bi-encoder shortlist, cross-encoder rerank** — and the reason is arithmetic, not fashion.

## 5. Contrastive learning: where the geometry comes from

Training pulls **positive pairs** (query, relevant doc) together and pushes **negatives** apart:

- *Easy negatives* (random docs) teach coarse separation but the model stops learning once they're obviously far.
- *Hard negatives* (similar-but-not-relevant docs, e.g., same topic wrong answer) sharpen the boundary — most of modern embedding quality comes from hard-negative mining.
- The temperature parameter controls how hard the push is; too low and everything collapses, too high and nothing separates.

You won't train one in this module (the optional lab in the README sketches it with proper train/val/test splits), but you should know *why* hard negatives matter when you read a model card.

## 6. Dimensions, normalization, and the "more is better" trap

More dimensions are *capacity*, not quality. A 1024-d model trained on narrow data can lose to a 384-d model trained broadly. The only arbiter on your corpus is a benchmark (M09 gives you the harness). Extra dimensions cost real money: storage (4 bytes × dim × chunks), memory, and search time. `embed-6` in the dataset corpus is the trap question — the correct answer is "no, benchmark it."

## 7. Caching and model versioning

Embeddings are pure functions of (model, text) — so caching is safe and the win is large (`CachedEmbedder`):

- Cache key must include **model identity and dimension**; a stale hit across models is a correctness bug, not a saving (tested in `test_embeddings.py`).
- Re-embedding after a model change is **mandatory and total**: vectors from different models cannot be compared. Version the index (`PersistentVectorStore` refuses mismatched dimensions — fail loud, not wrong).

## 8. Cross-lingual retrieval (measured, not asserted)

`examples/03` on the EN/BN parallel corpus: BM25 scores **0/12** cross-language — no shared tokens across scripts. The HashEmbedder's 2/12 are noise-level coincidences. A multilingual neural embedder bridges the gap *because of its training objective* (parallel-text contrastive training), not because of anything in the retrieval machinery. Consequence for systems: in multilingual deployments, run lexical per-language and dense across languages, then fuse.

## 9. Failure modes

| Symptom | Cause | Probe |
|---|---|---|
| Semantic queries miss; exact queries hit | embedder too lexical (or hash-based) | paraphrase test: query vs 3 rewordings |
| Rare product codes unretrievable | dense models blur rare tokens | exact-code query set; add lexical branch |
| Quality dropped after "model upgrade" | mixed-model vectors in one index | check store dimension guard |
| Retrieval fine, everything else slow | no embedding cache | cache hit/miss counters |
| Long docs ranked low | unnormalized vectors + L2 store | check norms at index time |

## 10. Exercises and quiz

`exercises.md` (six, from hand-computing cosine to a cache-poisoning hunt) and `quiz.md`.

## 11. References

- Reimers, N. & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. https://arxiv.org/abs/1908.08977 — the bi-encoder pattern.
- Karpukhin et al. (2020). *Dense Passage Retrieval*. https://arxiv.org/abs/2004.04906 — the DPR training recipe (positives + hard negatives).
- Alammar, J. & Grootendorst, M. *Hands-On Large Language Models* (O'Reilly), ch. 2 & 10 — see `docs/book-guides/hands-on-llms.md`.
- MTEB leaderboard (retrieval tasks): https://github.com/embeddings-benchmark/mteb

## Optional advanced lab
Fine-tune a small embedder on licensed retrieval data with distinct train/val/test splits; keep hard negatives; report on the held-out set only.
