# Module 04 — Deep-Dive Notes: Search Infrastructure and Vector Databases

> Overview in the README; this is the systems-engineering view. Runnable: `examples/01_inverted_index.py`, `examples/02_exact_vs_ann.py`; storage concepts live in `src/rag_engineering/stores.py` (snapshots, durable commits) with tests in `tests/test_stores.py`.

## 1. Learning objective

Understand the data structures under every search engine (inverted index, ANN graphs), the storage lifecycle (segments, commits, tombstones, compaction, snapshots), and make grounded vector-store decisions instead of brand-driven ones.

## 2. Lexical side: the inverted index

```mermaid
flowchart LR
    D[Documents] --> T[Analyzer<br/>tokenize, lowercase]
    T --> TD[(Term dictionary<br/>fox, quick, the...)]
    TD --> P1[(Posting list: fox<br/>[d1:tf1, d4:tf1])]
    TD --> P2[(Posting list: quick<br/>[d1:tf1, d3:tf1])]
    Q[Query tokens] --> TD
    P1 --> M[Merge postings, rank by BM25]
    P2 --> M
    M --> R[Top-k]
```

The term dictionary is the vocabulary; posting lists are per-term sorted document records. **Query cost is proportional to posting-list length, not corpus size** — the property that makes lexical search scale. Our 60-line `InvertedIndex` (see `examples/01`) has every essential: df/idf statistics, idempotent add, deletion, and a search that never scans.

Real analyzers add stemming, stop-words, and synonyms — deliberately not in ours, so the mechanics stay visible.

## 3. Vector side: exact vs approximate

Exact kNN compares the query with every vector: recall 1.0, cost O(n·d). At millions of vectors that cost is the bottleneck, so ANN structures organize vectors to skip most comparisons:

- **HNSW** — layered proximity graphs; greedy descent from sparse long-range layers to dense short-range ones. Excellent recall/latency, memory-hungry (graph links), slow-ish builds.
- **IVF** — cluster vectors (k-means) into cells; probe only the nearest cells. Cheap, needs training, recall controlled by `nprobe`.
- **PQ (product quantization)** — compress each vector into byte-codes; massive memory savings at a quality cost; usually combined with IVF (IVF-PQ).

`examples/02` measures flat vs IVF on this machine and shows the single most important ANN lesson live: **default parameters are not a configuration, they're a bug** — IVF at `nprobe=1` had recall@10 ≈ 0.1 while probing 16 cells recovered ≈ 0.71 at a third of flat's latency at n=20k. The nprobe dial is literally recall↔latency.

## 4. Storage lifecycle (what `PersistentVectorStore` demonstrates)

Search engines are write-once-friendly: indexing appends a **segment**, and mutations are layered rather than in-place:

1. **Segment** — an immutable batch of indexed documents. Small at first; many segments would slow queries.
2. **Refresh** — making new segments searchable (near-real-time). Our store's in-memory rebuild is the toy version.
3. **Durable commit** — flushing to stable storage at a sync point. Ours is atomic: write temp file, `rename` — a crash leaves either the old or the new state, never a half-file.
4. **Tombstone** — deletion marker hiding a doc from search without rewriting its segment.
5. **Compaction** — background merge of small segments into large ones, physically dropping tombstoned docs. This is why deleted documents "eventually" free disk space.
6. **Snapshot / restore** — point-in-time copy of the committed state. Ours is a byte copy of the store file; `test_stores.py` proves mutate-then-restore rolls time back.

**Versioned index rebuilds**: the store refuses to load a file whose dimension doesn't match the current embedder — mixing model generations is a silent correctness bug, and the guard makes it loud.

## 5. Distributed concerns (architectural level)

These are explained rather than reimplemented (they need real clusters):

- **Sharding** splits the index across nodes; **query fan-out** asks every shard in parallel and merges. Distributed top-k merging means each shard returns its local top-k, and the merger re-ranks — correctness depends on shards being disjoint.
- **Replication** copies shards for throughput and availability; replicas can lag (eventual consistency), so a just-indexed document may be invisible for a moment.
- **Tail latency** is what users feel: p50 is fine while p99 (a slow shard, a GC pause) ruins the experience. SLOs are written against p95/p99, and per-shard **timeouts** bound the fan-out.
- **Backpressure**: when merge/rebalance can't keep up with writes, the engine throttles ingestion — better slow writes than a wedged cluster.

## 6. Choosing a vector store (decision matrix, dated December 2026)

> Free tiers and capabilities change — verify against each vendor's pricing/docs page before committing. This matrix records *decision criteria*, with our curriculum defaults starred.

| System | Type | Strengths | Watch out for | Curriculum role |
|---|---|---|---|---|
| NumPy / InMemoryStore* | library | exact, transparent, zero deps | O(n) scan, RAM only | teaching baseline, tests |
| FAISS* | library | fastest ANN research-grade, many index types | no server, no auth/HA — you build that | ANN labs (M04) |
| Chroma | embedded server | easiest local DX, filters | scale/multi-node stories | alt local option |
| Qdrant* | server | filters + payloads first-class, quantization, hybrid | ops burden if self-hosting | production-flavored labs |
| pgvector | Postgres extension | one DB for data + vectors, transactions, SQL | index tuning; not billion-scale | when Postgres already exists |
| OpenSearch / Elasticsearch | search platform | mature lexical + kNN (hybrid), ops tooling | heavyweight for small systems | hybrid at scale reference |

**Default stack decision (Pareto):** learn with `InMemoryVectorStore` (exact, debuggable) → scale experiments with `FaissVectorStore` → graduate to Qdrant when you need filters, persistence, and a server. Install only what a module needs (`.[faiss]`, `.[qdrant]`).

## 7. Failure modes and debugging

| Symptom | Cause | Probe |
|---|---|---|
| Recall drops after ANN switch | nprobe / efSearch defaults | compare ANN vs flat on a fixed query set |
| Deleted doc still returned | tombstone not yet compacted / index-sync bug | search by exact id after delete |
| Just-indexed doc invisible | refresh interval / replica lag | check refresh policy, retry after a beat |
| Query latency spikes at p99 | fan-out to a slow shard | per-shard timing, timeouts |
| Store refuses to load | embedder dimension mismatch (good!) | re-index with the new model |

## 8. Exercises and quiz

`exercises.md` (six, from posting-list arithmetic to snapshot/restore drills) and `quiz.md`.

## 9. References

- Malkov, Y. & Yashunin, D. (2016). *Efficient and robust approximate nearest neighbor search using HNSW graphs*. https://arxiv.org/abs/1603.09320
- Johnson, J. et al. (2019). *Billion-scale similarity search with GPUs* (FAISS). https://arxiv.org/abs/1702.08734
- Knize, N. *Scaling Search and Retrieval for Contextual AI* (O'Reilly) — the search-structures and index-durability chapters map directly to §§2–5. See `docs/book-guides/`.
- FAISS wiki: https://github.com/facebookresearch/faiss/wiki — index selection guide.
