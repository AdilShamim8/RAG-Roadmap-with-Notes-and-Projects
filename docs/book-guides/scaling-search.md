# Reading Guide — Scaling Search and Retrieval for Contextual AI
**Author:** Nicholas Knize | **Publisher:** O'Reilly — https://www.oreilly.com/library/view/scaling-search-and/0642572254056/

## Why it matters for RAG
RAG inherits every scaling problem of search: index structures, sharding, tail latency, durability. This book is the systems foundation under Modules 04–05.

## Topics mapped to this repo
| Book topic area | Our lesson |
|---|---|
| Search data structures (inverted indexes, posting lists) | M04 notes §2, `src/rag_engineering/lexicon.py` |
| Indexing & storage lifecycle (segments, commits, compaction) | M04 notes §4, `stores.py` (atomic commits, snapshots) |
| Query execution & distributed top-k | M04 notes §5 |
| Hybrid retrieval | M05 notes §3, `retrieval.py` (RRF) |
| Multimodal retrieval | M07 notes §6, multimodal example |
| Trustworthy infrastructure | docs/architecture/security.md |

## Original exercises (ours, not the book's)
1. Extend our InvertedIndex with a skip-list posting list; measure the speedup on long postings.
2. Add a segment-based write path to PersistentVectorStore; demonstrate compaction reclaiming deleted docs.
3. Simulate a 3-shard cluster in-process; implement distributed top-k merge and verify correctness vs single-shard.

## Follow-up research
HNSW paper (Malkov & Yashunin 2016), FAISS (Johnson et al. 2019), OpenSearch/Elasticsearch docs for production hybrid queries.
