# Reading Guide — LLM Engineer's Handbook
**Authors:** Paul Iusztin & Maxime Labonne | **Publisher:** O'Reilly — https://www.oreilly.com/library/view/llm-engineers-handbook/9781836200079/

## Why it matters for RAG
Production perspective: data engineering, feature/RAG pipelines, deployment, MLOps/LLMOps — the operational half of Module 10.

## Topics mapped to this repo
| Topic area | Our lesson |
|---|---|
| Data engineering & RAG feature pipelines | M02 notes (idempotent ingestion, state) |
| RAG inference pipelines | M10 capstone (online path) |
| LLM evaluation | M09 (metrics, datasets, runner) |
| Deployment architecture | M10 capstone (FastAPI, Docker, compose) |
| Inference performance | M03/M06 (batching, caching, rerank budgets) |
| MLOps/LLMOps | CI workflow, benchmarks with environment recording |

## Original exercises
1. Add a bounded-retry embedding adapter to the ingestion pipeline (backoff, per-doc failure isolation).
2. Add p95 latency instrumentation to the capstone; record before/after adding a reranker.
3. Write the rollout plan for an embedding-model upgrade (dual index, shadow traffic, cutover criteria).

## Follow-up research
LangSmith/OpenTelemetry tracing; vector DB ops guides (Qdrant); our docs/architecture/security.md hardening list.
