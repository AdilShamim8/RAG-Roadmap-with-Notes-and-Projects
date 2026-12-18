# Module 05 — Quiz (10 questions)

8+ → Module 06; 5–7 → revisit notes; <5 → redo the examples.

---

**1.** Write BM25's two parameters and name what each controls.

**2.** Why does BM25 saturate term frequency? What would search look like without saturation?

**3.** Give the RRF formula and explain why it avoids the score-normalization problem.

**4.** Doc A: rank 1 in the BM25 list only. Doc B: rank 3 in both lists. With k=60, which has the higher RRF score? Show the arithmetic.

**5.** What does MMR's λ parameter trade, and what happens at λ=1 and λ=0?

**6.** In the measured table (notes §5), why did hybrid lose to BM25 with the HashEmbedder — and when would that reverse?

**7.** One sentence each: fusion vs reranking — what do they do, and where do they sit in the pipeline?

**8.** Your corpus has product codes like `XJ-2200` that users query verbatim. Which branch should dominate, and why does the other struggle?

**9.** What does "authorization applies to every retrieval branch" mean operationally, and which historical bug (in this repo's audit) does it prevent?

**10.** When is a *simpler* retrieval pipeline the right engineering choice?

---

<details>
<summary>Answers</summary>

**1.** k1 ≈ 1.5: term-frequency saturation rate. b ≈ 0.75: document-length normalization strength.

**2.** The k1 term caps the contribution of repeated mentions: the 10th occurrence adds almost nothing. Without it, keyword-stuffed documents win — ranking becomes a word-count contest.

**3.** RRF(d) = Σ 1/(k + rank(d)) over lists. It consumes ranks only, so incomparable score scales (cosine vs BM25) never meet; distribution shape and outliers cannot distort the merge.

**4.** A: 1/61 ≈ 0.01639. B: 1/63 + 1/63 ≈ 0.03175. B wins — appearing in *both* lists at moderate rank beats dominating one list. That is RRF's core preference.

**5.** λ trades relevance to the query against redundancy with already-selected results. λ=1: pure relevance (≡ plain dense ordering). λ=0: pure diversity, ignoring the query after the first pick.

**6.** The HashEmbedder is lexical, so both branches encode similar word-overlap signals — fusion adds noise, not complementarity. It reverses when the dense branch is a real neural embedder whose misses differ from BM25's.

**7.** Fusion merges candidate lists cheaply *before* expensive scoring (shortlist stage). Reranking re-scores pairs jointly with a cross-encoder *after* the shortlist (final precision stage).

**8.** Lexical dominates: the code is an exact rare token that BM25 treats as high-IDF gold. Dense embedders blur rare subword pieces — XJ-2200 lands near every other code.

**9.** Every strategy (BM25, dense, fusion, rerank, cache) receives the request-scoped allow-list; no stage can admit an unauthorized candidate. It prevents the audited F7 defect: the original capstone filtered only the dense branch, so BM25 leaked cross-tenant documents into the fused result.

**10.** When measurement shows the added stage doesn't pay for itself (Δquality ≈ 0, Δlatency/cost > 0), or when operational simplicity is the dominant constraint — every stage is also a failure surface.

</details>
