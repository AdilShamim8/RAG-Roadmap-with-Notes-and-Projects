# Module 01 — Quiz (diagnostic, 10 questions)

Answers are at the bottom, separated so you can attempt honestly. Score yourself: 8+ ready for Module 02; 5–7 revisit the notes sections linked in the answers; <5 redo the examples.

---

**1.** What does RAG stand for, and what does the "A" contribute that a plain retrieval system lacks?

**2.** Name the two stages of a RAG pipeline and state which one runs per-query.

**3.** A model trained in 2023 is asked about a 2026 policy change. Without RAG, what are the two possible failure shapes?

**4.** True or false: more context is always better, so top-k should be as large as the context window allows.

**5.** Which claim must hold for RAG to answer a question correctly, even with a perfect generator?

**6.** Your system retrieved the right chunk but the answer is wrong. Is this a retrieval failure or a generation failure? Name the next metric you would look at.

**7.** Give one scenario where fine-tuning beats RAG and one where long-context beats RAG.

**8.** What does "abstention" mean in a RAG system, and why is it a feature rather than a bug?

**9.** In the offline stage, what four operations happen to a document between parsing and being searchable?

**10.** Why does the offline stage amortize while the online stage cannot?

---

<details>
<summary>Answers (attempt first)</summary>

**1.** Retrieval-Augmented Generation. The "A" — augmentation — means evidence is injected into the generation step; retrieval alone just returns documents, it does not compose answers.

**2.** Offline (ingest: parse → normalize → chunk → embed → index) and online (retrieve → context → generate). The online stage runs per query.

**3.** (a) Confident hallucination — fluent invention of the policy details; (b) refusal or outdated-answer if the model acknowledges its cutoff. RAG addresses both by fetching current evidence.

**4.** False. Beyond a point, extra context dilutes attention (lost-in-the-middle) and adds cost/latency; quality depends on *relevant* context, not total context.

**5.** The answer's evidence must exist in the corpus (first of the four first-principles claims — notes §3).

**6.** Generation failure. Next metric: faithfulness / answer correctness (Module 09), not precision@k.

**7.** Fine-tuning: style/format/behavior change (brand voice). Long-context: tiny, stable corpus with low query volume — simplest correct thing.

**8.** Declining to answer when evidence is insufficient. It converts silent hallucination into an explicit, honest failure — auditable and fixable.

**9.** Normalize, chunk, embed, index (parse precedes them).

**10.** Offline work is done once per document version and serves all future queries; online work is on every query's critical path, so its latency is user-visible every time.

</details>
