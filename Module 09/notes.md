# Module 09 — Deep-Dive Notes: Evaluation-Driven RAG Engineering

> Overview in the README; runnable suite: `examples/01_evaluation_suite.py`; metrics live in `src/rag_engineering/metrics.py` (hand-verified in `tests/test_metrics.py`).

## 1. Learning objective
Treat quality as measurable: design eval datasets, compute retrieval and generation metrics from scratch, run controlled comparisons, and iterate through error analysis — separating developer iteration from held-out measurement.

## 2. Offline vs online; component vs system
- **Offline** (dataset, repeatable): precision/recall/MRR/nDCG for retrieval; faithfulness/relevance/correctness for generation. Cheap, debuggable, no users harmed.
- **Online** (live traffic): latency, cache hit rate, thumbs-up rate. Only online metrics prove production behavior; only offline metrics localize *why*.
- **Component-level** metrics isolate the stage (retriever, generator, reranker); **system-level** metrics judge the user outcome. Debug with the first, report with the second.

## 3. Retrieval metrics (all implemented + hand-tested)
| Metric | Question it answers |
|---|---|
| Precision@k | Of the top-k, how much is relevant? |
| Recall@k | Of all relevant, how much did top-k find? |
| Hit rate@k | Did we find *anything* relevant? |
| MRR | How high does the first relevant result rank? |
| MAP | How well-ordered are all the relevant docs? |
| nDCG@k | Does the ranking respect graded relevance? |

Hand examples live in `tests/test_metrics.py` — e.g., nDCG with relevance {a:3, b:1} and ranking [b,a] equals (1+7/log2(3))/(7+1/log2(3)); reproduce it by hand before trusting the library.

## 4. Generation metrics — and their limits
- **Faithfulness**: answer supported by evidence? Our token-check is a strict *lower bound*; paraphrase-heavy faithful answers score low. RAGAS (optional adapter, pinned `0.2.*`) uses an LLM judge — with its own calibration caveats.
- **Faithfulness is NOT correctness**: if evidence is wrong, a faithful answer is still wrong. Faithfulness bounds fabrication, not error.
- **Citation validity/completeness**: fabricated citations are a distinct failure from bad answers — measured separately.
- **Abstention quality**: refuse unanswerable, answer answerable (`abstention_correctness`). Both error directions matter.
- **Noise sensitivity**: does the answer survive irrelevant context?

## 5. The bundled dataset (50 questions, 9 categories)
`datasets/rag-roadmap-core/`: exact, semantic, multi-document, multi-hop, unanswerable, contradictory, distracting, source-sensitive, permission-isolation. Unanswerable questions carry empty qrels by design (tested). Permission-isolation questions double as security regression inputs.

## 6. Error-analysis workflow (the human loop)
1. Collect traces → 2. inspect failures one by one → 3. design a failure taxonomy → 4. label examples → 5. measure annotator agreement (two humans needed) → 6. refine the rubric → 7. validate automatic evaluators against human labels → 8. fix the system → 9. re-run.
LLM-as-judge limitations: position bias, verbosity bias, self-preference, calibration drift. Judges are hypotheses until validated against human labels.

## 7. Dataset hygiene
- **Dev vs held-out**: tune on one, report on the other — anything else is studying the answer key.
- **Leakage**: reference answers or qrels phrasing copied into prompts/config leaks the test into the system.
- **Sampling**: stratify by category and difficulty; a headline mean hides per-category collapse.

## 8. Benchmark discipline
Every number ships with: hardware, Python/library versions, corpus size, strategy parameters, and the runner that produced it (`benchmarks/`). Estimated ≠ measured: the suite never fabricates token counts, costs, or confidence.

## 9. Agent evaluation (Part E)
Tool-selection correctness, argument validity, task completion, steps, evidence quality, termination reason, resource usage, multi-turn consistency. See M08 §7.

## 10. References
- Shankar, S. & Husain, H. *Evals for AI Engineers* (O'Reilly) — see `docs/book-guides/evals-for-ai-engineers.md`.
- RAGAS docs: https://docs.ragas.io/ | BEIR: https://github.com/beir-cellar/beir | MTEB: https://github.com/embeddings-benchmark/mteb

## RAGAS adapter (optional)
With `pip install ".[ragas]"` the pinned 0.2.x API (EvaluationDataset/SingleTurnSample) can consume our dataset via a thin adapter; the from-scratch metrics remain the deterministic baseline. We never present faithfulness scores as proof of factual correctness.
