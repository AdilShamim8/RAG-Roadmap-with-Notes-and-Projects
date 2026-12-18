# Module 04 — Quiz (10 questions)

8+ → Module 05; 5–7 → revisit notes; <5 → redo the examples.

---

**1.** What two data structures make up an inverted index, and what does each store?

**2.** Why is inverted-index query cost proportional to posting-list length rather than corpus size?

**3.** Name the three ANN structure families covered, with a one-phrase mechanism for each.

**4.** In `examples/02`, IVF with nprobe=1 had recall@10 ≈ 0.1 while flat had 1.0. What does raising nprobe trade, and which direction moves which metric?

**5.** Order these storage lifecycle events correctly: compaction, refresh, tombstone, segment creation, durable commit.

**6.** Why do search engines write tombstones instead of deleting in place?

**7.** What is distributed top-k merging, and what property must shards have for it to be correct?

**8.** A user complains a document they just uploaded isn't searchable for ~2 seconds. Name two plausible architectural causes.

**9.** Why does `PersistentVectorStore` refuse to load a store whose dimension doesn't match the embedder, instead of "best effort"?

**10.** Your corpus is 50k chunks, all in one Postgres already. Give the Pareto-principle store choice and one reason it beats standing up a dedicated vector DB.

---

<details>
<summary>Answers</summary>

**1.** The term dictionary (vocabulary → posting-list location) and posting lists (per-term sorted document records with term frequencies).

**2.** Query terms resolve to their posting lists via the dictionary; only documents in those lists are touched. Documents without the terms are never examined.

**3.** HNSW: layered proximity graphs, greedy descent. IVF: k-means cell clustering, probe nearest cells. PQ: vector compression into byte-codes (usually inside IVF).

**4.** nprobe trades latency for recall: raising it probes more cells → recall rises toward flat's 1.0 while per-query cost rises toward the flat scan.

**5.** Segment creation → refresh → durable commit → tombstone (on delete) → compaction (which physically clears tombstones).

**6.** Segments are immutable (append-friendly, cache-friendly, crash-safe); in-place deletion would require rewriting a whole segment per delete. The tombstone defers that cost to batched compaction.

**7.** Each shard returns its local top-k and the coordinator re-ranks the union. Correctness requires shards to be *disjoint* — otherwise duplicates/overcounts skew the merge.

**8.** Refresh interval (new segment not yet searchable) and replica lag (the queried replica hasn't caught up). Both are normal near-real-time behavior, not bugs.

**9.** Vectors from a different dimensionality (model generation) are incomparable garbage in this space; "best effort" would silently serve wrong rankings — a correctness bug disguised as resilience. Failing loud is the safe failure.

**10.** pgvector: the data already lives there (no new system to operate), transactions come free, and 50k vectors is far below the scale where a dedicated vector DB's advantages matter.

</details>
