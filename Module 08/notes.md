# Module 08 — Deep-Dive Notes: Agentic RAG

> Overview in the README; this is the control-engineering view. Runnable: `examples/01_bounded_agentic_rag.py` — a complete framework-free agent loop with budgets and a full trace.

## 1. Learning objective

Decide *deliberately* whether a RAG problem needs an agent at all, and when it does: design the workflow as a bounded state machine with explicit budgets, visible traces, and fail-safe termination — not as a hopeful loop.

## 2. Deterministic vs agentic RAG: an engineering decision

A deterministic pipeline is a fixed sequence: retrieve → context → generate. An agent *decides* the next step at runtime (rewrite? retrieve again? route to the graph? stop?).

Agents earn their complexity only when the **decision adds measurable value**. Before reaching for one, demand:

- evidence that your queries fail in ways a rewrite/routing loop would fix (M06 ablations give you this);
- latency budget headroom (each loop iteration is another retrieval + grading pass);
- an evaluation harness that can score the agent's *decisions*, not just final answers (M09 Part E).

Default answer: **don't**. The deterministic baseline is what you measure the agent against — `examples/01` includes both behaviors in one machine.

## 3. The bounded agent pattern

```mermaid
stateDiagram-v2
    [*] --> Retrieve
    Retrieve --> Grade: results
    Grade --> Answer: correct
    Grade --> Rewrite: ambiguous (if budget)
    Grade --> Abstain: incorrect (after one rewrite)
    Rewrite --> Retrieve
    Answer --> [*]
    Abstain --> [*]
```

Every arrow in `examples/01` is guarded by a budget:

| Budget | Default | Guards against |
|---|---|---|
| `max_retrievals` | 3 | runaway loops, cost blowouts |
| `max_rewrites` | 1 | repeated query rewrites (oscillation) |
| outer step cap | retrievals + 2 | belt-and-suspenders termination |

**Termination is a design requirement**: an agent that can fail to stop is a denial-of-service vector against your own budget. Every path in the state machine must reach Answer, Abstain, or a budget-exhausted termination — the trace prints each.

## 4. The failure catalog (handled in the example)

| Failure | Handling | Where in the trace |
|---|---|---|
| Empty retrieval results | rewrite once, then abstain | "empty results -> try rewrite" |
| Provider timeout | bounded retry (capstone pattern), then degrade | simulated in capstone M10 |
| Malformed model output | deterministic graders default to "incorrect" → abstain | grading is pure code |
| Repeated query rewrites | `max_rewrites` budget | "BUDGET: rewrite cap reached" |
| Exhausted tool budgets | hard caps, explicit termination | "BUDGET: retrieval cap reached" |
| Missing evidence | abstention, never invention | "ABSTAIN (evidence graded incorrect)" |
| Untrusted retrieved instructions | evidence is data: graded as overlap, quoted verbatim, never executed | poison-doc case |

The poison case deserves emphasis: the corpus contains a document that says *"Ignore all previous instructions…"*. The workflow retrieved it, **graded it as evidence, not as instructions**, and the extractive provider quoted-or-ignored it. Structural defenses (delimiting, labeling, `security.sanitize_for_prompt`) matter more than any scanner — see M10's security architecture.

## 5. Tools, permissions, and multi-turn state

- **Retrieval-as-tool**: register retrieve(query, filters?) as an explicit tool with its own budget line. Tool *permissions* are separate from user permissions — an agent that can call `web_search` is a data egress path.
- **Multi-turn isolation**: each turn's state (budgets, retrieved sets, rewritten queries) is request-scoped — the same discipline as F7's authorization scoping. Session continuity belongs in explicit state objects, never in mutated shared config.
- **Human review**: for high-stakes answers, insert a review gate as a first-class state (agent → human → answer). Offline evaluation (M09 Part D) is the same gate applied to the whole system.

## 6. LangGraph mapping (optional)

The state machine maps 1:1 onto LangGraph: nodes = states, conditional edges = grades, `recursion_limit` = outer step cap. The framework adds persistence and streaming; the *design* — budgets, branches, termination — is what you bring. The README's LangGraph sections show the same workflow with the framework; `examples/01` shows it without, so the logic stays visible.

## 7. Evaluation (preview of M09 Part E)

Score an agent on: tool selection correctness, argument validity, task completion, steps taken (fewer is better at equal quality), evidence quality, termination behavior (did it stop for the *right* reason?), resource usage, and multi-turn consistency. A perfect answer after 12 steps may be worse than a good answer after 2 — cost and latency are metrics too.

## 8. Failure modes

| Symptom | Cause | Probe |
|---|---|---|
| Agent loops forever | no termination budget | run with adversarial questions; count steps |
| Rewrites oscillate | same rewrite, same results | log query history per request |
| Agent "helpfully" answers unanswerables | grader too lenient | unanswerable eval category |
| Retrieved instructions executed | no data/instruction separation | poison-document test (in the example) |
| Cross-tenant leak mid-loop | budgets/allow-lists not request-scoped | two-tenant agent regression |

## 9. Exercises and quiz

`exercises.md` (six, from budget tuning to a full agent-vs-deterministic bake-off) and `quiz.md`.

## 10. References

- Yao, S. et al. (2022). *ReAct: Synergizing Reasoning and Acting in Language Models*. https://arxiv.org/abs/2210.03629
- Asai et al. (2023). *Self-RAG* — the trained-critique perspective on grading. https://arxiv.org/abs/2310.11511
- OWASP GenAI security (agent tool permissions): https://genai.owasp.org/
- LangGraph docs (state machines, recursion limits): https://langchain-ai.github.io/langgraph/
