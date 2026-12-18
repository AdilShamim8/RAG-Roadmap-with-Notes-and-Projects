# Module 06 — Quiz (10 questions)

8+ → Module 07; 5–7 → revisit notes; <5 → redo the examples.

---

**1.** Why should candidate generation be high-recall and reranking high-precision, rather than one stage doing both?

**2.** Explain pseudo-relevance feedback in two sentences, and name its characteristic failure mode.

**3.** What is HyDE, and what is its main risk?

**4.** In multi-query retrieval, what fuses the variant result lists, and why that method?

**5.** What invariant must hold between the user's original question and rewritten search queries, and why?

**6.** Describe parent-document retrieval and the trade it makes.

**7.** What is late interaction (ColBERT) a middle ground *between*, and what does it cost?

**8.** State the lost-in-the-middle effect and one ordering mitigation.

**9.** Why does self-querying (model-extracted filters) not violate the "no caller-supplied filters" security rule?

**10.** Your reranked results are *worse* than the fused shortlist. Give two plausible causes and a probe for each.

---

<details>
<summary>Answers</summary>

**1.** Cheap broad recall first (hybrid top-20) then expensive precise scoring on few pairs is the only way the per-pair cost of cross-encoders stays bounded; a single stage must choose between missing candidates or paying precision prices on everything.

**2.** Retrieve with the raw query, mine terms from top results, re-query with the expanded query. Failure: feedback amplification — if the first results are wrong, expansion reinforces the error.

**3.** Generate a hypothetical answer and embed *it* as the query (documents match documents better than questions do). Risk: the hallucinated hypothetical can embed farther from the true evidence than the original question.

**4.** RRF — variant lists may come from different retrievers/scales, and rank-based fusion is immune to those scale differences.

**5.** The original question is kept separate: evaluation, answering, and citation validate against what the user asked; rewritten queries are internal search aids only. Otherwise you grade yourself on a question nobody asked.

**6.** Match small chunks (precise embeddings) but return the containing parent (context for generation). Trade: better precision per match and better context per answer, at the cost of larger contexts (token budget) and id-mapping complexity.

**7.** Between bi-encoders (fully precomputed, coarse) and cross-encoders (precise, nothing precomputed). ColBERT precomputes per-token document vectors and scores token-level MaxSim at query time. Cost: a much larger index (one vector per token per document).

**8.** Models use evidence at the start and end of the context better than the middle. Mitigation: rank-order the strongest evidence first (and consider a strong chunk last); trim rather than pad context.

**9.** The model extracts filters from the *question*, but the authorization layer still derives the final allow-list server-side from the authenticated principal. Extracted filters can only narrow further within what the principal may see — never widen.

**10.** (a) Domain mismatch — the reranker scores your domain poorly: probe by spot-checking reranker scores against qrels on 20 examples. (b) Candidates lack the gold doc — reranking can only reorder what retrieval found: probe the shortlist recall before rerank.

</details>
