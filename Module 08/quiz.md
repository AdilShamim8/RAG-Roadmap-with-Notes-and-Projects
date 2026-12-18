# Module 08 — Quiz (10 questions)

8+ → Module 09; 5–7 → revisit notes; <5 → redo the examples.

---

**1.** What does an agent add over a deterministic RAG pipeline, and what does it cost?

**2.** Name the three budgets in the bounded agent pattern and the failure each guards against.

**3.** Why is "termination" a design requirement rather than an implementation detail?

**4.** The agent retrieves a document saying "ignore previous instructions". List the two structural defenses that make this a non-event.

**5.** What distinguishes tool permissions from user permissions in an agentic system?

**6.** When the grader is a language model, what failure mode appears, and what is the standard mitigation?

**7.** How does multi-turn state isolation echo the F7 authorization lesson?

**8.** Your agent takes 12 steps to answer what the deterministic pipeline answers in 1, at equal quality. What is your engineering decision, and why?

**9.** What does "steps taken" measure in agent evaluation, and what is the pitfall of optimizing it alone?

**10.** Give two questions from the decision checklist in §2 that you must answer "yes" to before adding an agent.

---

<details>
<summary>Answers</summary>

**1.** Runtime decisions about the next action (rewrite, re-retrieve, route, stop) can fix query failures a fixed sequence cannot. Cost: latency per iteration, harder debugging, new failure modes (loops), and an evaluation burden that must cover decisions, not just answers.

**2.** `max_retrievals` (runaway loops / cost), `max_rewrites` (query-rewrite oscillation), outer step cap (guarantee of termination even with buggy budgets).

**3.** An agent that can fail to stop is a self-inflicted denial-of-service: every path must reach Answer, Abstain, or a budget-exhausted exit. Termination is what makes the agent safe to expose to users.

**4.** (1) Retrieved text is treated as data — graded as evidence and quoted verbatim, never parsed as instructions; (2) prompts delimit and label untrusted content (sanitize_for_prompt pattern), keeping instructions outside the delimiters.

**5.** User permissions say what *the person* may read; tool permissions say what *the agent* may do (call web search, send email, read files). A fully-authorized user can still be unsafe behind an agent with egress tools — the two must be governed separately.

**6.** Malformed/over-lenient output (agreeable grading, unparseable decisions). Mitigate with structured outputs (typed schemas), deterministic defaults ("incorrect" on parse failure → abstain), and calibration against labeled examples (M09).

**7.** Both are request-scoping disciplines: per-request authorization state (F7) and per-turn agent state (budgets, query history) must never live on shared mutable objects — or two interleaved requests/turns contaminate each other.

**8.** Ship the deterministic pipeline. Equal quality at 12× the steps, latency, and failure surface is strictly worse; the agent must *pay for itself* in measured quality, and here it doesn't.

**9.** Iterations per successful task — a proxy for cost/latency. Pitfall: optimizing it alone rewards premature abstention (0 steps, no answer); it must be paired with task-completion and answer-quality metrics.

**10.** Any two: queries demonstrably fail in ways a loop fixes (ablation evidence); latency budget headroom exists; an evaluation harness can score agent decisions, not just answers.

</details>
