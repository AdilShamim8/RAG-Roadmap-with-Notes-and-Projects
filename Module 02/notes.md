# Module 02 — Deep-Dive Notes: Document Processing and Ingestion Engineering

> The README is the overview; this is the engineering deep dive. Runnable artifacts: `examples/01_ingestion_pipeline.py`, `examples/02_chunking_strategies.py`, and the ablation in `benchmarks/`.

## 1. Learning objective

Design and operate an ingestion pipeline that is **idempotent**, **incremental**, **provenance-preserving**, and **synchronized** — and choose chunking strategies by measurement, not folklore.

## 2. Why ingestion is where RAG quality is born

Every downstream stage consumes what ingestion produced. A retrieval miss is often a chunking mistake; a stale answer is often an update-handling bug; a permission leak is often missing metadata. The pipeline in `src/rag_engineering/ingestion.py` encodes these lessons:

```mermaid
flowchart LR
    A[Raw documents] --> B[Parse]
    B --> C[Normalize<br/>unicode, boilerplate, whitespace]
    C --> D[Hash<br/>change detection]
    D --> E{Changed?}
    E -- no --> F[(skip — idempotent)]
    E -- yes --> G[Chunk]
    G --> H[Metadata + provenance]
    H --> I[Embed]
    I --> J[(Index: lexical + dense)]
    D -.duplicate content, different source.-> K[flag, keep both]
```

## 3. Normalization: three honest operations

1. **Unicode normalization (NFC)** — composed forms make "café" equal "café" however it was typed. Never destroys language content (Bengali survives — tested).
2. **Boilerplate removal** — cookie banners, "skip to content", page numbers are noise that pollutes embeddings and BM25 statistics. Pattern-based, conservative: a false removal is worse than a miss.
3. **Whitespace collapse** — PDF reflow produces multi-space runs; excessive blank lines break paragraph detection.

What we deliberately do *not* do: aggressive stop-word stripping or stemming at ingestion time. That belongs to the lexical index analyzer, where it can be tuned per field.

## 4. Chunking: the highest-leverage knob

The chunk is the atom of retrieval: it is what gets embedded, scored, ranked, cited, and authorized. The five strategies in `src/rag_engineering/chunking.py`:

| Strategy | Cuts at | Strength | Weakness |
|---|---|---|---|
| Fixed | character count | trivial, predictable | mid-word/mid-sentence cuts |
| Token | estimated token budget | budget-aware | same boundary blindness (est. is chars/4) |
| Sentence | sentence boundaries | facts stay whole | long sentences overflow |
| Recursive | para → sentence → word | natural fallback chain | more code paths |
| Semantic | topic drift (similarity drop) | one topic per chunk | embedding cost per boundary |

**Overlap** duplicates boundary content so a fact split at position *k* still appears whole in one chunk — at the price of index size (measured in `examples/02`).

**Parent–child relationships**: index small precise chunks, but return the larger parent for context. Our schemas support this via `Chunk.document_id` + `index`; the retrieval lab (M06) exercises it.

## 5. Identity: hashing and stable IDs

Stable identity is what makes updates and deletes possible:

- `document_id = hash(source)` — stable across content edits, so updates *replace* instead of duplicate.
- `chunk_id = document_id + position + hash(content)` — an edited chunk gets a new id (upsert-able); an unchanged one is a no-op.
- `content_hash` of the normalized text — change detection and duplicate flagging.

**Provenance rule (the F8 lesson):** duplicate content arriving from two sources is *flagged, not merged*. Same bytes from `docs/a.md` (team-a) and `mirror/b.md` (team-b) remain separate documents with their own tenants — because merging would silently import one team's access boundary onto the other's content.

## 6. Incremental ingestion and deletion

The state file maps `document_id → {source, content_hash, chunk_ids, version}`:

- **Skip unchanged** — hash comparison short-circuits before any embedding cost.
- **Update** — delete the old chunk ids from *both* index branches, index the new ones, bump version.
- **Delete** — same dual-branch removal; a deletion that only cleans the vector store leaves BM25 serving ghost results (a real production bug class).
- **Crash safety** — state writes are atomic (temp file + rename), so a crash mid-run never corrupts the ledger.

## 7. Backpressure, retries, batches (operational notes)

- Ingest in **batches** (embedding APIs and local models both amortize per-call overhead).
- **Retry with exponential backoff** on transient provider failures; fail the *document*, not the *run*, and report which documents failed.
- **Backpressure**: when the index refresh rate cannot keep up with ingestion, queue and shed load — never block the online path behind offline work.

These are covered conceptually here; the capstone (M10) shows the bounded-retry pattern in code.

## 8. Failure modes and debugging

| Symptom | Likely cause | Probe |
|---|---|---|
| Duplicate results for one fact | re-ingestion without idempotency | inspect state file `chunk_ids` |
| Stale answer after a doc edit | update path didn't delete old chunks | search for the *old* phrasing |
| BM25 finds it, dense doesn't (or vice versa) | chunk boundary split the fact | read the chunk pair around the boundary |
| Wrong tenant sees a document | metadata missing at ingest | check `Chunk.metadata.tenant` in the index |
| Ingestion slower each run | no skip-unchanged short-circuit | watch duration across runs in the report |

## 9. Exercises

See `exercises.md` — six exercises from hash debugging to a full update/delete scenario.

## 10. Active recall

- Why does duplicate content from two sources stay *two* documents?
- What breaks if `chunk_id` ignores position? If it ignores content?
- Which normalization steps are safe for Bengali text, and how do you know?
- Why must deletion touch both index branches?

## 11. References

- `src/rag_engineering/{chunking,ingestion,ids,text}.py` — the implementations these notes describe.
- `benchmarks/chunking_ablation.py` — chunk size/overlap tied to retrieval quality with recorded results.
- Knize, N. *Scaling Search and Retrieval for Contextual AI* (O'Reilly) — indexing and storage chapters; see `docs/book-guides/`.
