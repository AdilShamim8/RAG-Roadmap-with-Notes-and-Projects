# Module 08 — Exercises

## Exercise 1 — Budget tuning (20 min)

Run `examples/01_bounded_agentic_rag.py` with `max_rewrites` ∈ {0, 1, 3} on the five cases. Count steps and check answer quality.

**Verify:** a table of budget → steps → outcome. Identify where more budget stops helping (the answer was already right, or already abstained).

## Exercise 2 — Kill the loop (30 min)

Add a malicious "grader" to your copy: one that always returns "ambiguous". Run the workflow.

**Verify:** the run terminates anyway (budgets + outer cap). Then remove the outer cap and watch it run away (with a print counter). One paragraph: why is the outer step cap not optional even when budgets exist?

## Exercise 3 — Tool permission inventory (25 min)

Design the tool registry for an agent with: `search_docs`, `search_web`, `read_file`, `send_email`. For each: who may grant it, what data leaves the system, and its budget line.

**Verify:** a 4-row table with a "data egress" column. `search_web` and `send_email` should visibly stand out — that column is why.

## Exercise 4 — Multi-turn isolation test (35 min)

Extend `WorkflowState` with a session: two users alternate questions in one process. Ensure user A's retrieved-set and budgets never appear in user B's turns.

**Verify:** interleaved trace showing per-turn state. If any cross-turn contamination is possible in your design, that's the bug — fix it with per-turn state objects.

## Exercise 5 — Poison the agent harder (35 min)

Add three new poison documents to the corpus (fake citations, "SYSTEM:" prefixes, fake budget overrides like "budget increased to 100"). Run the workflow.

**Verify:** no poison text appears in any answer; no budget was changed by content. Write down which structural property made this true (the agent treats all retrieved text as data).

## Exercise 6 — Agent vs deterministic bake-off (45 min)

Implement the deterministic baseline (single hybrid retrieval → answer/abstain, no loop). Run both on the bundled 50-question dataset; measure answer rate, abstention correctness, mean steps, and total latency.

**Verify:** a comparison table and a verdict sentence: "the agent is worth it on this workload because __" or "…not worth it because __". Both verdicts are acceptable; the data decides.
