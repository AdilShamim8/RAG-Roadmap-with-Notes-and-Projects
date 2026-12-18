# Module 04 — Exercises

## Exercise 1 — Posting-list arithmetic (15 min)

Index these three docs with `InvertedIndex`: "red apple", "green apple pie", "apple apple sauce". Without running a query, write down df("apple") and each doc's tf. Then verify with `document_frequency` and `postings_for`.

**Verify:** df=3; tfs are 1, 1, 2.

## Exercise 2 — Prove search doesn't scan (20 min)

Add a `counter` to your own copy of `InvertedIndex.search` that increments per posting-list read. Index 100 docs where only 2 contain the term "zebra". Query "zebra".

**Verify:** reads ≈ 2 (plus one per query term), not 100. One sentence on why this matters at 10M documents.

## Exercise 3 — The nprobe dial (25 min, needs `[faiss]`)

Modify `examples/02_exact_vs_ann.py`: sweep `nprobe` over `[1, 4, 8, 16, 32, 64]` at n=20,000. Record recall@10 and latency for each.

**Verify:** a table where recall rises monotonically and latency rises with it. Identify the "knee" — the nprobe where recall gain per ms drops sharply. That knee is your production setting candidate.

## Exercise 4 — Durable commit semantics (25 min)

Using `PersistentVectorStore` in a temp dir: upsert a chunk, then simulate a crash *between* the temp write and the rename (monkeypatch `Path.replace` to raise). Reload the store.

**Verify:** the old state loads intact — no partial file is ever visible. Then explain (one paragraph) why the temp+rename pattern gives you this for free.

## Exercise 5 — Snapshot and restore drill (30 min)

Build a store with 10 chunks; snapshot; delete 5 and modify 2; restore the snapshot. Then:

**Verify:** all 10 original chunks are back and search works; the modified versions are gone (point-in-time recovery). Write down one real-world scenario where this saves you (hint: bad re-index with a buggy embedder).

## Exercise 6 — Decision memo (35 min)

You must pick a store for: 50k chunks, per-tenant filtering required, existing Postgres, team of 3, no dedicated ops. Write a one-page memo using the §6 matrix.

**Verify:** the memo names a primary choice, two alternatives, the deciding criteria, and one rejected option *with the reason*. No choice without a stated trade-off.
