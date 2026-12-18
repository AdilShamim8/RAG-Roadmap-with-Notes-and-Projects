# Reading Guide — Evals for AI Engineers
**Authors:** Shreya Shankar & Hamel Husain | **Publisher:** O'Reilly — https://www.oreilly.com/library/view/evals-for-ai/9798341660717/

## Why it matters for RAG
Evaluation is the discipline that separates vibes from engineering. Relevant chapters: 3 (error analysis), 4 (collaborative eval), 5 (automated evaluators), 6 (multi-turn), 7 (RAG evaluation), 8 (agent evaluation), 9 (CI/CD), 10-12 (human review).

## Topics mapped to this repo
| Chapter topic | Our lesson |
|---|---|
| Error analysis (ch. 3) | M09 notes §6 (workflow), exercises |
| Automated evaluators (ch. 5) | metrics.py + LLM-judge limits notes |
| RAG evaluation (ch. 7) | M09 suite + bundled 50-question dataset |
| Agent evaluation (ch. 8) | M08 notes §7 |
| CI/CD for evals (ch. 9) | .github/workflows/ci.yml |
| Human review (ch. 10-12) | rubric exercise, agreement measurement |

## Original exercises
1. Run our error-analysis loop on 20 failures; produce a labeled taxonomy with counts.
2. Validate a token-overlap judge against your own 20 human labels; report disagreement cases.
3. Add an eval gate to CI that fails on recall@5 regression >5% vs the recorded baseline.

## Follow-up research
RAGAS docs; BEIR methodology; our benchmarks/ results-format convention.
