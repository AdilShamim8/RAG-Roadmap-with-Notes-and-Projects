# Module 02 — Quiz (10 questions)

8+ → Module 03; 5–7 → revisit notes sections in the answers; <5 → redo the examples.

---

**1.** List the three normalization operations applied before chunking, and one thing deliberately *not* done at ingestion time.

**2.** Why is `document_id` bound to the *source* while `chunk_id` includes the *content hash*?

**3.** An ingestion run crashes halfway. What does the state file guarantee about the next run, and why (which write pattern)?

**4.** Duplicate content arrives from two sources in different tenants. What is the correct behavior, and what would merging them break?

**5.** Which chunking strategy cuts at topic boundaries, and what does it cost?

**6.** What is chunk overlap for, and what does it cost?

**7.** A document was edited and re-ingested, but BM25 still returns the old text. What bug is this, and which code path fixes it?

**8.** Why is `token` chunking's budget only approximate in this codebase, and what would make it exact?

**9.** Name two operational safeguards for production ingestion (batching/retry/backpressure family).

**10.** Bengali text goes through the pipeline. Which stages could silently corrupt it, and how do the tests guard against that?

---

<details>
<summary>Answers</summary>

**1.** Unicode NFC normalization, boilerplate removal, whitespace collapse. Deliberately not done: stemming/stop-word stripping (belongs to the lexical analyzer).

**2.** `document_id` stable across edits → updates *replace* the document instead of duplicating it. `chunk_id` includes content → an edited chunk gets a new id and can be upserted, an unchanged one is a no-op.

**3.** The next run resumes cleanly: state writes are atomic (temp file + rename), so the ledger is never half-written; unchanged documents skip, changed ones re-ingest.

**4.** Flag as duplicate, ingest both, keep separate provenance and tenants. Merging would apply one source's access boundary to the other's content — a cross-tenant leak by construction.

**5.** Semantic chunking (cut where adjacent-sentence similarity drops). Cost: embedding every boundary decision, plus a threshold to tune.

**6.** Overlap duplicates boundary content so facts split at a cut still appear whole in one chunk. Cost: larger index, duplicated content in contexts, more storage.

**7.** Index-sync bug: the update path deleted stale chunks from only one branch (or neither). Fix: deletion must remove old `chunk_ids` from both the vector store and the lexical index (`ingestion.py` update path).

**8.** It estimates tokens as chars/4 (`basic_token_count`). Exact budgeting needs the actual model tokenizer (the `[local]` extra provides one).

**9.** Any two of: batch embedding to amortize overhead; bounded retries with exponential backoff per document; fail the document not the run; queue/backpressure so ingestion never blocks the online path.

**10.** Unicode normalization (a destructive form could), tokenization (a Latin-only regex would drop Bengali words). Tests: `test_text.py` asserts Bengali survives normalization and tokenizes into Bengali tokens.

</details>
