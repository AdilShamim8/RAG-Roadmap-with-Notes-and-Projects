# Module 02 — Exercises

## Exercise 1 — Watch normalization work (15 min)

Feed this through `normalize_text` in a scratch script:

```
Accept all cookies

Skip to main content

Café   menus   use   Unicode. আমি বাংলা লিখি.


Page 7
```

**Verify:** boilerplate gone, whitespace collapsed, "Café" and the Bengali sentence intact. Then try NFD input "cafe\u0301" and confirm NFC output equals "café".

## Exercise 2 — Break stable IDs on purpose (20 min)

Using `chunk_id` from `src/rag_engineering/ids.py`: build ids for (doc, index 0, "alpha"), then (doc, index 0, "beta"), then (doc, index 1, "alpha").

**Verify:** you can predict — before running — which pairs differ. Explain to yourself what an upsert would do in each case.

## Exercise 3 — Idempotency audit (25 min)

Copy `examples/01_ingestion_pipeline.py` to a scratch file. Remove the `if existing and ...` skip by calling `ingest_text` with slightly *different whitespace* each time (e.g., append one space). Observe chunk counts grow.

**Verify:** you can explain why whitespace-only changes defeat hash-based skip (hint: hash is over normalized text — did normalization run first?). Then check the actual behavior: `normalize_text` collapses whitespace, so the hash *should* match. Does it? Prove it with `content_hash(normalize_text(a)) == content_hash(normalize_text(b))`.

## Exercise 4 — The provenance trap (30 min)

Ingest the same content twice with different tenants (`team-a`, `team-b`) using the pipeline. Retrieve it as each tenant's `allowed_ids`.

**Verify:** each tenant sees only their own copy. Then write two sentences on why a "smart" dedup that merges them would be a security bug, not an optimization.

## Exercise 5 — Update + delete scenario (35 min)

Using the pipeline: ingest v1, edit the document (add a paragraph), ingest v2, then delete the document entirely. After *each* step, search for (a) an unchanged fact, (b) the added fact, (c) a removed fact, using both `bm25` and `dense` retrievers.

**Verify:** a 3×3 (steps × facts) × 2 (retrievers) matrix of expected vs observed results, all green. Any red cell is an index-sync bug — find it before moving on.

## Exercise 6 — Choose a chunking strategy with data (45 min)

Run `examples/02_chunking_strategies.py` on *your own* document (replace `SAMPLE`). Then run the ablation harness in `benchmarks/chunking_ablation.py` with `--corpus` pointing at a text file of yours.

**Verify:** one paragraph arguing for a strategy for your corpus, citing at least two numbers from the runs (chunk count, boundary %, retrieval quality, or latency). No paragraph without numbers.
