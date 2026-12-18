# Module 07 — Exercises

## Exercise 1 — Honesty audit (20 min)

Take the table in `notes.md` §2. Find one blog post or tutorial that describes a prompted self-check as "Self-RAG".

**Verify:** you can name precisely what the tutorial implemented and which trained component from the paper it lacks. Two sentences, in your own words.

## Exercise 2 — Add a relation, break a hop (25 min)

Extend `examples/01_graph_rag.py`'s TRIPLES with `("ada", "worked_with", "mary_somerville")`. Re-run the 4-hop question.

**Verify:** the answer is unchanged (the path through babbage is intact) — then add a second question that *requires* the new relation, and write its hop chain in the same explicit style.

## Exercise 3 — Entity resolution autopsy (30 min)

Add `("lovelace", "wrote", "first_algorithm")` to the triples (Ada = Lovelace, unresolved). Query the graph for `objects_of("ada", "wrote")`.

**Verify:** you observe the split-brain — the graph now has two nodes for one person and traversal through "ada" misses "lovelace" facts. Fix it with a merge (or an `alias` relation) and verify the hop answers are stable.

## Exercise 4 — Grader calibration (35 min)

Build a tiny evidence-grading function (query-overlap based). Label 20 (query, chunk) pairs from the bundled dataset as good/bad evidence by hand. Measure your grader's agreement.

**Verify:** confusion matrix (agreement, false-pass, false-fail). One paragraph: what would a *trained* grader (per CRAG/Self-RAG) need to beat your heuristic?

## Exercise 5 — Modality locator design (30 min)

`examples/02_multimodal_retrieval.py` cites `report.pdf#page=4#table=1`. Design the locator scheme for: a chart inside a slide deck, an image region inside a page, a cell range inside a spreadsheet.

**Verify:** each locator is parseable (you can write a regex for it), unique, and stable across re-ingestion. Locators are citations' foundation — vague locators are vague citations.

## Exercise 6 — Hybrid vector + graph retrieval (45 min)

Combine: vector search to find *entry entities* in a question (the bundled corpus + the graph from `examples/01`), then graph expansion one hop from those entities, then merge results with RRF.

**Verify:** on 3 multi-hop questions, the hybrid answers match pure graph traversal; on 3 single-hop questions, it beats pure graph (no traversal needed). This is the pragmatic GraphRAG pattern used in production.
