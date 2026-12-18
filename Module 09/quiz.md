# Module 09 — Quiz (10 questions)

**1.** Why must evaluation be separated from generation in the metric taxonomy?
**2.** Give the nDCG formula and explain what IDCG represents.
**3.** Why is faithfulness not proof of factual correctness?
**4.** What are the two error directions in abstention quality?
**5.** Why does RRF-fused hybrid need component-level (not just end-to-end) metrics?
**6.** Name three LLM-as-judge biases and one mitigation each.
**7.** What is dataset leakage in RAG evaluation? Give a concrete example.
**8.** Dev/held-out split purpose, and what "tuning on the test set" does to your numbers.
**9.** What seven quantities does the agent evaluation track?
**10.** What environment facts must accompany any benchmark number?

<details><summary>Answers</summary>

**1.** Retrieval metrics localize whether evidence was found; generation metrics whether the answer deserved it. Debug with the first, report with the second.
**2.** DCG@k = Σ (2^rel_i − 1)/log2(i+1); IDCG is the DCG of the ideal ordering — nDCG is the ratio (1.0 = perfect).
**3.** Faithfulness only checks consistency with retrieved evidence; wrong/incomplete evidence makes a faithful answer wrong. It bounds fabrication, not error.
**4.** Hallucinating on the unanswerable; refusing the answerable. `abstention_correctness` scores both.
**5.** Fusion can hide branch failures (one branch's win cancels the other's miss); per-branch metrics tell you which branch to fix.
**6.** Position bias (shuffle candidates), verbosity bias (length-normalize), self-preference (validate against human labels).
**7.** Test-set information influencing the system — e.g., qrels phrasing copied into prompts or prompts tuned on eval questions.
**8.** Tune on dev, measure once on held-out. Tuning on the test set inflates scores (optimism gap) while generalization drops.
**9.** Tool-selection correctness, argument validity, task completion, steps, evidence quality, termination behavior, resource usage (+ multi-turn consistency).
**10.** Hardware, Python/library versions, corpus size and composition, strategy parameters, and the runner itself.
</details>
