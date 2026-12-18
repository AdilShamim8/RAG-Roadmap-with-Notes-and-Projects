<div align="center">

# RAG Roadmap — Notes & Projects
### From first principles to a production-grade Enterprise Knowledge Assistant

<img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
<img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
<img src="https://img.shields.io/badge/tests-190%2B%20passing-brightgreen" alt="tests">
<img src="https://img.shields.io/badge/default%20stack-no%20API%20key%20required-success" alt="no key needed">

**A complete, runnable curriculum for Retrieval-Augmented Generation engineering —**
**notes, working code, measured benchmarks, projects, tests, and a deployable capstone.**

[Quick start](#-quick-start) · [Modules](#-learning-path-modules-0110) · [Projects](#-projects) · [Benchmarks](#-measured-benchmarks) · [Guides](#-research--reading-guides)

</div>

---

## What this repository teaches

1. **First-principles RAG** — why it exists, when not to use it, and a framework-free pipeline you can read end to end.
2. **Ingestion engineering** — idempotent pipelines with provenance, updates, and deletion sync.
3. **Embeddings** — similarity math by hand, bi- vs cross-encoder economics, caching, multilingual reality.
4. **Search infrastructure** — inverted indexes, ANN (HNSW/IVF/PQ), storage lifecycle, store selection.
5. **Retrieval engineering** — BM25, dense, hybrid RRF, MMR, reranking, all measured.
6. **Advanced retrieval** — query transformations, parent-document, budgets, ablations.
7. **Advanced architectures** — research vs adaptation honesty, GraphRAG, multimodal (complete).
8. **Agentic RAG** — bounded state machines, budgets, poison-proof by construction.
9. **Evaluation** — metrics from scratch, a 50-question dataset, a runnable suite, error analysis.
10. **Production capstone** — FastAPI service, tenant isolation, Docker, tests.

**Who it's for:** engineers who want RAG they can *debug*, not just prompt. Prerequisites: Python, basic linear algebra, willingness to hand-compute a cosine.

## 🚀 Quick start

```bash
git clone https://github.com/AdilShamim8/RAG-Roadmap-with-Notes-and-Projects.git
cd RAG-Roadmap-with-Notes-and-Projects
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q                            # full suite green
python "Module 01/examples/01_framework_free_rag.py"   # your first RAG pipeline
```

No API key. No Docker needed. ~10 minutes from clone to first answer-with-citations.

Optional extras: `.[api]` capstone service · `.[faiss]` ANN labs · `.[local]` neural embeddings · `.[qdrant]` · `.[ragas]`

## 🗺️ Learning path (Modules 01–10)

| Module | Topic | Deep dive | Runnable examples | Quiz |
|---|---|---|---|---|
| 01 | RAG fundamentals & architecture | [notes](Module%2001/notes.md) | [pipeline](Module%2001/examples/01_framework_free_rag.py), [decision demo](Module%2001/examples/02_rag_vs_finetuning_decision.py) | [quiz](Module%2001/quiz.md) |
| 02 | Document processing & ingestion | [notes](Module%2002/notes.md) | [ingestion](Module%2002/examples/01_ingestion_pipeline.py), [chunking](Module%2002/examples/02_chunking_strategies.py) | [quiz](Module%2002/quiz.md) |
| 03 | Embeddings & representation | [notes](Module%2003/notes.md) | [similarity](Module%2003/examples/01_similarity_math.py), [bi/cross](Module%2003/examples/02_biencoder_vs_crossencoder.py), [EN/BN](Module%2003/examples/03_bilingual_retrieval.py) | [quiz](Module%2003/quiz.md) |
| 04 | Search infrastructure & stores | [notes](Module%2004/notes.md) | [inverted index](Module%2004/examples/01_inverted_index.py), [ANN](Module%2004/examples/02_exact_vs_ann.py) | [quiz](Module%2004/quiz.md) |
| 05 | Core retrieval engineering | [notes](Module%2005/notes.md) | [strategy comparison](Module%2005/examples/01_retrieval_strategies.py) | [quiz](Module%2005/quiz.md) |
| 06 | Advanced retrieval & reranking | [notes](Module%2006/notes.md) | [transformations](Module%2006/examples/01_query_transformations.py) | [quiz](Module%2006/quiz.md) |
| 07 | Advanced architectures (GraphRAG, multimodal) | [notes](Module%2007/notes.md) | [graph](Module%2007/examples/01_graph_rag.py), [multimodal](Module%2007/examples/02_multimodal_retrieval.py) | [quiz](Module%2007/quiz.md) |
| 08 | Agentic RAG (bounded) | [notes](Module%2008/notes.md) | [state machine](Module%2008/examples/01_bounded_agentic_rag.py) | [quiz](Module%2008/quiz.md) |
| 09 | Evaluation-driven engineering | [notes](Module%2009/notes.md) | [eval suite](Module%2009/examples/01_evaluation_suite.py) | [quiz](Module%2009/quiz.md) |
| 10 | Production capstone | [notes](Module%2010/notes.md) | [FastAPI service](projects/06-production-capstone/) | [quiz](Module%2010/quiz.md) |

Every module follows the standard format: objective → first principles → implementation → failure modes → debugging → exercises → quiz → references.

## 🧩 Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (amortized)"]
        A[Documents] --> B[Parse & normalize] --> C[Chunk] --> D[Embed] --> E[(Lexical + vector index)]
    end
    subgraph Online["Online (per query)"]
        Q[Request] --> H[Authenticate] --> I[Authorize: server-derived allow-list]
        I --> J[Hybrid retrieval — both branches filtered] --> K[RRF fusion]
        K --> L[Context budget] --> M[Generate] --> N[Citations / abstain]
    end
    E --> J
```

One reusable package — `src/rag_engineering/` — is the single source of truth; every module and project imports it (no divergent copies). See [docs/architecture/system-overview.md](docs/architecture/system-overview.md).

## Projects

| # | Project | Location |
|---|---|---|
| 1 | Local Knowledge Assistant (no API key) | [projects/01-local-knowledge-assistant](projects/01-local-knowledge-assistant/) |
| 2 | Metadata-aware ingestion pipeline | [projects/02-document-ingestion](projects/02-document-ingestion/) |
| 3 | Hybrid search comparison lab | [projects/03-hybrid-search](projects/03-hybrid-search/) |
| 4 | Multimodal document retrieval | [projects/04-multimodal-rag](projects/04-multimodal-rag/) |
| 5 | Bounded agentic retrieval workflow | [projects/05-agentic-rag](projects/05-agentic-rag/) |
| 6 | **Production capstone: Enterprise Knowledge Assistant** (FastAPI + Docker + tests) | [projects/06-production-capstone](projects/06-production-capstone/) |

## 📊 Measured benchmarks

Recorded with environment + caveats in [benchmarks/results/](benchmarks/results/):

- **Retrieval comparison** (bundled 50-question dataset, HashEmbedder lexical baseline): BM25 MRR **0.852**, hybrid+rerank **0.745**, hybrid **0.680**, dense(hash) **0.497**. Honest caveat: the default embedder is lexical — rerun with `.[local]` for semantic numbers.
- **Chunking ablation**: recall@5 by chunk size — 128: **0.37**, 256: **0.79**, 512: **0.81**, 1024: **0.81** (small chunks shred context on this corpus; gains flatten ≥512).

Run them yourself: `python benchmarks/retrieval_comparison.py` · `python benchmarks/chunking_ablation.py`

## 🧪 Testing & CI

190+ tests: schemas, text, chunking, IDs, lexicon (hand-verified BM25), embeddings, stores (persistence/snapshots), retrieval (RRF math), **security (two-tenant isolation, concurrency, fail-closed)**, metrics (hand-computed), evaluation, datasets, generation (abstention/citations), ingestion, and the capstone API. CI: [.github/workflows/ci.yml](.github/workflows/ci.yml) (Python 3.10–3.12).

## 🔒 Security engineering

Retrieved documents are untrusted data — never instructions. The enforced invariants (see [SECURITY.md](SECURITY.md) and [docs/architecture/security.md](docs/architecture/security.md)): authorization on *every* retrieval branch; request-scoped filters (the original capstone's shared-state mutation bug is fixed and regression-tested); fail closed; server-derived permissions; authorization-aware cache keys; prompt-injection resistance. Aligned with [OWASP GenAI](https://genai.owasp.org/). The capstone demonstrates patterns — it is a reference, not a hardened product.

## 📚 Research & reading guides

- [Research library](docs/research-library.md) — 12 verified seminal papers (RAG, SBERT, DPR, BM25, HNSW, RRF, ColBERT, HyDE, Self-RAG, CRAG, GraphRAG, Lost-in-the-Middle) mapped to lessons.
- [Book guides](docs/book-guides/) — original guides for *Scaling Search and Retrieval*, *Hands-On LLMs*, *LLM Engineer's Handbook*, and *Evals for AI Engineers* (topic mapping + original exercises; no book content reproduced).
- [Interview bank](resources/interview-bank.md) — 100 original practice questions with answers (not employer-verified).

## 📋 Status

| Area | Status |
|---|---|
| Modules 01–10 (notes, examples, exercises, quizzes) | ✅ complete |
| Multimodal RAG (was "coming soon") | ✅ complete (text/table/figure fusion) |
| Evaluation suite + 50-question dataset | ✅ complete |
| Production capstone (FastAPI, Docker, tests) | ✅ complete |
| Benchmarks with recorded results | ✅ complete (2 harnesses) |
| Security regression suite | ✅ complete (two-tenant) |
| GitHub Pages site | ❌ not built (explicitly not verified — see audit docs) |
| Neural embedding benchmarks | ⏳ rerun with `.[local]` (recorded numbers are lexical-baseline, labeled) |

Full audit trail: [docs/REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md) → [COVERAGE_MATRIX.md](docs/COVERAGE_MATRIX.md).

## 🤝 Contributing & License

[CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · MIT [LICENSE](LICENSE)

---

<div align="center">

**Author: Adil Shamim** · [GitHub](https://github.com/AdilShamim8)

Built as a working curriculum: every claim runnable, every number measured, every failure mode tested.

</div>
