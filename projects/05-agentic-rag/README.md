# Project 5 — Bounded Agentic Retrieval Workflow

**Problem:** decide when a corrective loop (grade → rewrite → retry → abstain) beats a single-shot pipeline.
**Implementation:** `Module 08/examples/01_bounded_agentic_rag.py` (state machine, budgets, trace, poison handling).
**Run:** the example above — five cases including unanswerable, poisoned, and tiny-budget runs.
**Tests:** exercise 6's bake-off harness; security suite for authorization threading.
**Evaluation:** answer rate, abstention correctness, mean steps, total latency vs the deterministic baseline.
**Common failures:** infinite loops (no budgets), oscillating rewrites, agreeable graders, instruction injection from corpus.
**Extensions:** route to graph retrieval (M07); add a human-review state; port the state machine to LangGraph (recursion_limit = outer cap).
