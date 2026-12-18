# Module 01 — Exercises

Each exercise lists what to do and how to verify it. Work in order; each builds on the last. Solutions are in your head and in the test suite — the point is the doing.

## Exercise 1 — Read a RAG system like an engineer (15 min)

Open `examples/01_framework_free_rag.py`. Without running it, annotate each line with the pipeline stage it belongs to (offline vs online). Then run it and check yourself.

**Verify:** you can point at (a) the chunking decision, (b) the retrieval strategy, (c) the context budget, (d) the abstention condition.

## Exercise 2 — Break the retriever on purpose (20 min)

Modify a copy of the example: replace the `hybrid` retriever with `bm25`, then with `dense` (the `build_retrievers` factory returns both). Ask the question "What happens during the offline stage of RAG?" under each strategy.

**Verify:** you observe at least one question that one strategy answers and the other misses. Write down *why* (lexical vs lexical-Overlap failure) in one sentence each.

## Exercise 3 — Tune abstention (25 min)

`ExtractiveProvider(min_relevance=...)` decides when the system abstains. Sweep `min_relevance` over `[0.0, 0.05, 0.15, 0.3, 0.5]` against the four questions in the example.

**Verify:** for each value, note (answered correctly, answered wrongly, abstained on answerable). Which value gives zero hallucinations with the fewest lost answers? There is a trade-off curve, not a free lunch — sketch it.

## Exercise 4 — Top-k and the context budget (20 min)

Sweep `top_k` from 1 to 5 and `ContextBuilder(max_tokens=...)` from 100 to 2000 in a copy of the pipeline. Record when answers start including the *second* citation.

**Verify:** you can explain the relationship between top-k, budget, and citation count. Where does more context stop helping and start diluting?

## Exercise 5 — Your own corpus (45 min)

Replace `CORPUS` in a copy of the example with five paragraphs from any document you own (a README, lecture notes, a manual). Add one question that is answerable and one that is not.

**Verify:** the pipeline answers the answerable question with a correct citation and abstains on the other. If it fails, diagnose which of the four first-principles claims broke (see `notes.md` §3).

## Exercise 6 — Write the failure report (30 min)

Run your pipeline from Exercise 5 on ten questions. For each answer, label it: `correct`, `correct-but-vague`, `wrong-evidence`, `abstained-should-have-answered`, `answered-should-have-abstained`.

**Verify:** every question has exactly one label and you have one improvement hypothesis per failure label. (This is the error-analysis loop from Module 09, practiced early.)
