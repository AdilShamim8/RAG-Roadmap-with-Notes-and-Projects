# Module 03 — Quiz (10 questions)

8+ → Module 04; 5–7 → revisit notes; <5 → redo the examples.

---

**1.** Define an embedding in one sentence, including what "similar" depends on.

**2.** After L2 normalization, what is dot product equal to, and why do stores normalize at index time?

**3.** When do euclidean distance and cosine similarity rank differently? Give a concrete 2-D example.

**4.** Why can vectors from two different embedding models never be compared, and what must a system do when the model changes?

**5.** What do hard negatives contribute during contrastive training that random negatives do not?

**6.** A bi-encoder's big advantage and a cross-encoder's big advantage — one phrase each.

**7.** True or false: a 1024-dimension embedding model always retrieves better than a 384-dimension one.

**8.** BM25 on English queries against a Bengali corpus scores 0/12. Why, and what kind of model fixes it?

**9.** What two things must an embedding cache key include, and what bug does a stale hit cause?

**10.** Your semantic queries miss but exact-keyword queries hit. Name the likely embedder property and the standard architectural fix.

---

<details>
<summary>Answers</summary>

**1.** A function from text to a vector in R^d trained so that semantic similarity becomes geometric proximity; what counts as "similar" is fixed by the training data and objective.

**2.** Cosine similarity. Normalizing once at index time makes every query a plain dot product — one matrix multiply, the fastest ranking operation available.

**3.** When vector magnitudes differ: [1,0] vs [10,0] are cosine-identical (1.0) but euclidean-distant (9). Magnitude-varied corpora get silently punished by L2 ranking.

**4.** Each model defines its own space with its own notion of similarity; coordinates have no cross-model meaning. The system must re-embed the whole corpus, rebuild the index, and version it (the store's dimension guard refuses mixing).

**5.** They sharpen the decision boundary: similar-but-irrelevant documents teach the model the *fine* distinctions; random negatives are trivially separated and stop teaching quickly.

**6.** Bi-encoder: document vectors precompute → scales to millions. Cross-encoder: sees token-level query-document interaction → far more precise per pair.

**7.** False. Dimensions are capacity, not quality — the training data and objective decide; benchmark on your corpus (and mind storage/memory: 4 bytes × dim × chunks).

**8.** The scripts share no tokens, so lexical matching cannot bridge languages. A multilingual neural embedder (trained with parallel-text contrastive objectives) maps both languages into one space.

**9.** Model identity and dimension. A stale hit serves vectors from a different space — silently wrong rankings dressed up as a cache speed-up.

**10.** The embedder is (effectively) lexical — it matches surface forms, not meaning. Fix: add a properly trained dense embedder, and keep the lexical branch for exact terms (hybrid, Module 05).

</details>
