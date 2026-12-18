# RAG Engineering Interview Bank — 100 practice questions with answers

> Original practice questions written for this curriculum. Not verified questions from any employer. Ten sections × ten questions. Answers are concise by design — expand aloud in interviews.

## Foundations (1-10)
1. What does RAG stand for and what problem does it solve? — Retrieval-Augmented Generation; grounds LLM answers in retrieved evidence, reducing hallucination and staleness.
2. Parametric vs external knowledge? — Weights (fixed, fast, stale) vs fetched documents (fresh, citable, query-time cost).
3. Offline vs online pipeline stages? — Ingest/normalize/chunk/embed/index vs retrieve/context/generate.
4. When is RAG the wrong tool? — Small stable corpora (prompt-stuff), style/behavior goals (fine-tune), or when retrieval quality can't be made reliable.
5. RAG vs long-context? — Cost scales with evidence size (RAG) vs corpus size per query (long-context); citations and access control favor RAG.
6. What is grounded generation? — Answers constrained to retrieved evidence, with abstention when evidence is insufficient.
7. Why do RAG answers support citations? — Evidence has identity: chunk ids map to sources/pages.
8. First debugging step for wrong answers? — Separate retrieval metrics from generation metrics; localize the failing stage.
9. What is an abstention threshold? — Minimum evidence relevance below which the system refuses rather than guesses.
10. Name three common RAG failure modes. — Retrieval miss, chunk amputation, grounding failure (also: permission leak, abstention failure).

## Embeddings (11-20)
11. What is an embedding? — Text mapped to a vector where the training objective makes similarity geometric proximity.
12. Sparse vs dense representations? — Term-keyed, exact, interpretable vs continuous, paraphrase-robust, weak on rare exact terms.
13. Cosine vs dot product? — Angle vs angle+magnitude; identical ranking after L2 normalization.
14. Why normalize before indexing? — Dot products become cosine; ranking follows direction, not document length.
15. Bi-encoder vs cross-encoder? — Separate encodings (precomputable, scalable) vs joint scoring (precise, per-pair cost).
16. What are hard negatives and why do they matter? — Similar-but-irrelevant training pairs; they sharpen embedding boundaries.
17. Do more dimensions mean better quality? — No; capacity ≠ quality. Benchmark on your domain; dimensions cost storage/compute.
18. What happens when you change embedding models? — Spaces are incomparable; full re-embed, rebuild, and version the index.
19. What must an embedding cache key include? — Model identity + dimension; else stale hits silently corrupt rankings.
20. Why does BM25 fail across languages? — Scripts share no tokens; only multilingual *training* bridges the gap.

## Search algorithms (21-30)
21. BM25's components? — Saturating TF (k1), IDF, length normalization (b).
22. What does k1 control? — TF saturation rate; without it, keyword stuffing wins.
23. What does b control? — Length normalization strength.
24. What is an inverted index? — Term dictionary + posting lists; query cost ∝ postings, not corpus.
25. What's in a posting list? — Doc ids + term frequencies for one term.
26. Why does an analyzer matter? — Tokenization/stemming decisions change every posting list downstream.
27. What is TF-IDF's blind spot vs BM25? — No saturation or length normalization.
28. When does lexical beat dense? — Rare identifiers, exact codes, cross-terminology-stable queries.
29. What is pseudo-relevance feedback? — Mine terms from top results to expand the query; risk: feedback amplification.
30. What is a score threshold used for? — Pruning weak evidence; feeding abstention; must be validated per model.

## Vector indexes (31-40)
31. Exact vs ANN trade? — Recall 1.0 at O(n) vs tunable recall at large speedups.
32. How does HNSW work? — Layered proximity graphs; greedy descent from sparse to dense layers.
33. How does IVF work? — K-means cells; probe nearest nprobe cells.
34. What does PQ do? — Compresses vectors to byte-codes for memory (usually within IVF).
35. What is the nprobe/efSearch dial? — Recall↔latency; defaults are not a config, they're a bug.
36. What is a segment? — Immutable indexed batch; many small ones slow queries.
37. What is a tombstone? — Deletion marker deferring physical removal to compaction.
38. What is compaction? — Background merge of segments reclaiming tombstones.
39. What is a durable commit? — Sync point; atomic temp-file+rename makes crashes safe.
40. Why do stores refuse mismatched dimensions? — Mixing model generations is silent wrongness; fail loud.

## Advanced retrieval (41-50)
41. What problem does RRF solve? — Fusing incomparable score scales using only ranks: Σ 1/(k+rank).
42. Fusion vs reranking? — Cheap list merge before scoring vs expensive joint scoring after shortlist.
43. What does MMR optimize? — Relevance minus redundancy; λ is the dial.
44. What is parent-document retrieval? — Match small chunks, return the larger parent (precision + context).
45. What is late interaction (ColBERT)? — Per-token vectors, query-time MaxSim; between bi- and cross-encoders.
46. HyDE and its risk? — Embed a hypothetical answer; hallucination can embed farther from truth.
47. When does query decomposition pay? — Compound questions whose halves dilute a single query.
48. What is self-querying? — Model extracts structured filters from the question; server still derives authorization.
49. Lost-in-the-middle? — Edges of context used best; order strongest evidence first.
50. Why keep the original question separate from rewrites? — Evaluate and cite against what the user asked.

## RAG evaluation (51-60)
51. P@k vs R@k? — Of top-k how much is relevant vs of relevant how much is in top-k.
52. MRR? — Mean of 1/rank of first relevant result.
53. MAP vs MRR? — All relevant positions averaged vs first hit only.
54. nDCG and IDCG? — Discounted gain over ideal discounted gain; graded relevance supported.
55. Why separate retrieval and generation metrics? — Localize failures to the stage; debug with component, report with system metrics.
56. Is faithfulness correctness? — No; faithful-to-wrong-evidence is still wrong.
57. Citation validity vs completeness? — Fabricated citations vs uncited evidence; different failures.
58. Two abstention error directions? — Answering unanswerable; refusing answerable.
59. Why a held-out set? — Tuning on eval is studying the answer key; optimism gap inflates scores.
60. Three LLM-judge biases? — Position, verbosity, self-preference; mitigate by shuffling, normalizing, validating vs humans.

## Agentic systems (61-70)
61. When is an agent justified? — Measurable query failures a loop fixes, latency headroom, decision-level evaluation.
62. Which budgets must agents have? — Retrievals, rewrites, outer step cap (termination guarantee).
63. Why is termination a requirement? — A non-terminating agent is self-inflicted DoS.
64. Tool permissions vs user permissions? — What the agent may do vs what the user may read; govern separately.
65. How do you handle malformed model output? — Structured outputs, deterministic default (abstain), never crash the loop.
66. Multi-turn state isolation? — Per-turn state objects; same discipline as request-scoped auth.
67. What does the agent trace give you? — Decisions, budget spends, termination reason — the audit trail.
68. Poison-document defense? — Retrieved text is data: delimited, labeled, graded as evidence, never executed.
69. How do you evaluate agents? — Tool selection, arguments, completion, steps, evidence, termination reason, resources.
70. Agent took 12 steps vs 1-step baseline at equal quality — ship which? — The baseline; complexity must pay for itself.

## Production system design (71-80)
71. What belongs in /health vs /ready? — Process alive vs able to serve (index loaded, deps up).
72. Why fail closed on auth errors? — Anonymous fallback turns outage into breach.
73. Where do tenant filters apply? — Inside every retriever, store, reranker, and cache key.
74. Cache key contents? — Tenant + user + strategy + query (authorization-aware).
75. What does a request id buy? — Correlation across logs, traces, and user reports.
76. Bounded retries mean? — Max attempts, exponential backoff, fail the document not the run.
77. Backpressure? — Throttle ingestion so offline work never blocks the online path.
78. Versioned index rebuilds? — New index alongside old, shadow-validate, atomic cutover.
79. What do you monitor? — p50/p95 latency, error rate, cache hit rate, retrieval quality drift, cost.
80. Snapshot/restore purpose? — Point-in-time recovery from bad re-indexes or corruption.

## Debugging (81-90)
81. Right evidence, wrong answer — which stage? — Generation; check faithfulness.
82. No evidence found for a known fact — first probe? — Was the fact split by chunking? Read the boundary.
83. Hybrid worse than BM25 alone — cause? — Branches agree; fusion adds noise.
84. Deleted doc still returned — cause? — One index branch missed the delete (sync bug).
85. ANN quality collapsed — cause? — Untuned nprobe/efSearch or too few training points.
86. Stale answer after document edit — cause? — Update path didn't remove old chunks.
87. Same query, different answers per tenant — is it a bug? — No, if authorization differs; verify cache keys.
88. Retrieval fine, answers vague — cause? — Context dilution; check budget and ordering.
89. How do you prove a fix worked? — Before/after on the same eval set with environment recorded.
90. Where do you look for silent data leaks? — Logs (redaction), caches (keys), citations (unauthorized metadata).

## Security (91-100)
91. The core prompt-injection defense? — Structural: retrieved text is data; delimit, label, never execute.
92. Why is "filter only the dense branch" a vulnerability? — The lexical branch leaks unauthorized docs into fused results.
93. What is the F7 bug class? — Mutating shared retriever config for filtering: races + stale filters across requests.
94. How do you prevent caller-supplied filter escalation? — No filter parameter in the API; server derives allow-lists.
95. Why are caches a security surface? — Query-only keys serve one tenant's answer to another.
96. What must logs never contain? — Tokens, keys, unauthorized document content.
97. What does fail closed mean concretely? — Unauthenticated → 401, never anonymous access.
98. Tenant isolation test design? — Two tenants, restricted docs, concurrent queries, all branches checked.
99. Is the demo service production-secure? — No; reference patterns only — see the hardening checklist.
100. Where is the RAG-specific OWASP guidance? — https://genai.owasp.org/

## How to use
Cover the answer, answer aloud, then compare. Sections map to modules 01–10 in order.
