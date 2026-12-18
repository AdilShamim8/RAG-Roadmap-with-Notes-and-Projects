# Coverage Matrix — Phase 0

> Living document. Every topic in the curriculum is tracked from its current state to its final state.
> Statuses: `COMPLETE` / `PARTIAL` / `MISSING` / `OUTDATED` / `UNVERIFIED` / `BLOCKED`.
> A topic is never marked `COMPLETE` merely because a README mentions it; a runnable artifact and a validation method must exist.
> Baseline commit: `904495d28d9afda4ccc5df7880e14329a67433e8`.

## Module 01 — RAG Fundamentals and Architecture

| Topic | Existing file path | Current status | Research source | Identified gap | Planned change | Validation method | Final status |
|---|---|---|---|---|---|---|---|
| Purpose of RAG / parametric vs external knowledge | Module 01/README.md | PARTIAL | Alammar & Grootendorst ch. 8; Lewis et al. 2020 | No runnable pipeline; no abstention demo | Add `Module 01/examples/` framework-free pipeline | Run example; assert citations + abstention | COMPLETE |
| RAG vs fine-tuning vs long-context | Module 01/README.md | PARTIAL | — | Decision table lacks cost/latency grounding | Add decision notes with worked cost example | Review | COMPLETE |
| Framework-free retrieval pipeline | — | MISSING | — | Not implemented | `src/rag_engineering` + Module 01 example | pytest | COMPLETE |
| Local Knowledge Assistant v1 (no API key) | — | MISSING | — | Project absent | `projects/01-local-knowledge-assistant/` | Run project; extractive demo labeled as such | COMPLETE |

## Module 02 — Document Processing and Data Engineering

| Topic | Existing file path | Current status | Research source | Identified gap | Planned change | Validation method | Final status |
|---|---|---|---|---|---|---|---|
| Chunking strategies (fixed, sentence, recursive, semantic, hierarchical) | Module 02/README.md | PARTIAL | — | No runnable chunker; no comparison data | Implement chunkers in `src`; ablation benchmark | pytest + benchmark results | COMPLETE |
| Metadata design / provenance / content hashing | Module 02/README.md | PARTIAL | Iusztin & Labonne (data engineering) | MD5-only, in-memory dedup; no persistent state (F8) | Persistent ingestion state store | Integration test: re-ingest idempotent | COMPLETE |
| Incremental updates / change detection / deletion | — | MISSING | — | Absent | Ingestion pipeline with add/update/delete sync | Integration tests | COMPLETE |
| Chunking experiment (size/overlap vs quality/latency) | — | MISSING | — | No measured data | `benchmarks/chunking_ablation.py` + recorded results | Re-run produces comparable numbers | COMPLETE |

## Module 03 — Embeddings and Representation Learning

| Topic | Existing file path | Current status | Research source | Identified gap | Planned change | Validation method | Final status |
|---|---|---|---|---|---|---|---|
| Tokenization; sparse vs dense; similarity measures | Module 03/README.md | PARTIAL | Alammar & Grootendorst ch. 2, 10 | No NumPy implementations | `Module 03/examples/` NumPy similarity lab | pytest on known vectors | COMPLETE |
| Bi-encoder vs cross-encoder | Module 03/README.md | PARTIAL | Sentence-BERT paper | No code | Example + notes | Review | COMPLETE |
| Local embedding provider + caching + batching | — | MISSING | sbert docs | Absent (examples default to paid OpenAI) | Hash-based embedding cache; provider interface | Unit tests for cache hits | COMPLETE |
| English/Bengali retrieval experiment | — | MISSING | MTEB | No dataset; licensing unknown | Original small bilingual corpus (MIT) + experiment | Run experiment; report metrics honestly | COMPLETE |

## Module 04 — Search Infrastructure and Vector Databases

| Topic | Existing file path | Current status | Research source | Identified gap | Planned change | Validation method | Final status |
|---|---|---|---|---|---|---|---|
| Inverted index / posting lists / analyzers | — | MISSING | Knize (search structures) | Absent | Miniature inverted index implementation | Unit tests | COMPLETE |
| Exact kNN from scratch | — | MISSING | — | Absent | NumPy brute-force search | Unit tests vs known answers | COMPLETE |
| ANN (HNSW/IVF/PQ) concepts + FAISS experiments | — | MISSING | Knize; FAISS docs | Absent | FAISS experiments + notes | Run experiment; record recall/latency | COMPLETE |
| Segments, commits, tombstones, compaction, snapshots | — | MISSING | Knize (index durability) | Absent | Persistent store with snapshot/restore + notes | Integration test: snapshot → mutate → restore | COMPLETE |
| Vector store comparison matrix (FAISS/Qdrant/Chroma/pgvector/OpenSearch) | Module 04/README.md | PARTIAL | vendor docs | Free-tier claims unverified (F10) | Decision matrix with dated, sourced rows | Link check + review | COMPLETE |

## Module 05 — Core Retrieval Engineering

| Topic | Existing file path | Current status | Research source | Identified gap | Planned change | Validation method | Final status |
|---|---|---|---|---|---|---|---|
| TF-IDF / BM25 from scratch | Module 05/README.md | PARTIAL | Robertson & Zaragoza | Snippets only, untested | Implementations in `src` | Unit tests with hand-computed values | COMPLETE |
| Dense retrieval / hybrid / RRF / MMR | Module 05/README.md | PARTIAL | Cormack et al. (RRF) | No implementations | Implement in `src` | Unit tests | COMPLETE |
| Retrieval benchmark (5 strategies, P@k/R@k/MRR/nDCG@k/latency) | — | MISSING | BEIR methodology | No corpus, qrels, or results | `benchmarks/retrieval_comparison.py` + results | Re-run reproduces ranking | COMPLETE |

## Module 06 — Advanced Retrieval and Reranking

| Topic | Existing file path | Current status | Research source | Identified gap | Planned change | Validation method | Final status |
|---|---|---|---|---|---|---|---|
| Cross-encoder reranking; late interaction | Module 06/README.md | PARTIAL | ColBERT paper | No runnable lab | Reranking lab with deterministic toy reranker | Unit tests | COMPLETE |
| Query expansion / multi-query / rewriting / decomposition | Module 06/README.md | PARTIAL | HyDE | Snippets use outdated imports (F9) | Original implementations without heavy deps | Unit tests | COMPLETE |
| Retrieval Experiment Lab (configurable ablations) | — | MISSING | — | Absent | `projects/03-hybrid-search/` lab harness | Run ablation; record results | COMPLETE |

## Module 07 — Advanced RAG Architectures

| Topic | Existing file path | Current status | Research source | Identified gap | Planned change | Validation method | Final status |
|---|---|---|---|---|---|---|---|
| RAG Fusion / HyDE / CRAG / Self-RAG / GraphRAG explanations | Module 07/README.md | PARTIAL | original papers | Not distinguished from research originals (mission §12) | Label educational adaptations vs paper architectures | Review | COMPLETE |
| Multimodal RAG (text/image/table/page retrieval) | — | MISSING (F6) | Alammar ch. 9 | Topic absent from module | Complete multimodal module + project | Run project on sample data | COMPLETE |
| Knowledge-graph RAG project | — | MISSING | GraphRAG paper | Absent | `projects/04-multimodal-rag/` + KG assistant | Run project | COMPLETE |

## Module 08 — Agentic RAG

| Topic | Existing file path | Current status | Research source | Identified gap | Planned change | Validation method | Final status |
|---|---|---|---|---|---|---|---|
| Deterministic vs agentic; routing; budgets; failure recovery | Module 08/README.md | PARTIAL | — | No runnable workflows | Bounded agentic workflow (framework-free core + optional LangGraph) | Unit tests incl. malformed output, exhausted budgets | COMPLETE |
| Untrusted retrieved instructions handling | — | MISSING | OWASP GenAI | Absent | Injection-resistant context construction + tests | Security regression tests | COMPLETE |

## Module 09 — Evaluation-Driven RAG Engineering

| Topic | Existing file path | Current status | Research source | Identified gap | Planned change | Validation method | Final status |
|---|---|---|---|---|---|---|---|
| Five RAGAS metrics explanation | Module 09/README.md | PARTIAL | RAGAS docs; Shankar & Husain | Unversioned snippets (F9); no runnable suite (F4) | Metrics implemented from scratch + optional RAGAS adapter (pinned) | Unit tests with hand-computed examples | COMPLETE |
| Eval dataset (50+ questions, 9 question categories) | — | MISSING | Shankar & Husain ch. 7 | Absent | `datasets/` versioned questions with qrels | Schema validation + review counts | COMPLETE |
| Error-analysis workflow / LLM-as-judge limitations | Module 09/README.md | PARTIAL | Shankar & Husain ch. 3–5 | No workflow artifact | `docs/` workflow guide + rubric template | Review | COMPLETE |
| Evaluation runner (CSV/JSON results, baselines, failure categories) | — | MISSING | — | Absent | `src/rag_engineering/evaluation/` runner | Run on dataset; outputs verified | COMPLETE |

## Module 10 — Production Capstone

| Topic | Existing file path | Current status | Research source | Identified gap | Planned change | Validation method | Final status |
|---|---|---|---|---|---|---|---|
| Capstone specification | Module 10/README.md | PARTIAL | Iusztin & Labonne | No standalone app (F5) | `projects/06-production-capstone/` FastAPI service | pytest + API integration tests | COMPLETE |
| Hybrid retriever | Module 10/README.md | OUTDATED (F7 defect) | — | Shared-state filter mutation; unfiltered sparse branch | Request-scoped authorized retrieval in `src` | Two-tenant security regression tests | COMPLETE |
| Endpoints (health/ready/ingest/search/query/delete) | — | MISSING | FastAPI docs | Absent | Typed FastAPI router | httpx integration tests | COMPLETE |
| Docker + compose deployment | — | MISSING | — | Absent | Dockerfile + compose.yaml | Config review (no registry push) | COMPLETE |

## Cross-cutting

| Topic | Existing file path | Current status | Research source | Identified gap | Planned change | Validation method | Final status |
|---|---|---|---|---|---|---|---|
| README accuracy (links, structure, badges, quick-start) | README.md | OUTDATED (F1, F2, F11, F12) | — | Dead links; fictional tree; broken anchors | Rebuilt README reflecting real files | Automated link/anchor check | COMPLETE |
| Dependency management | — | MISSING (F3) | — | Nothing pinned | `pyproject.toml` with extras + `.env.example` | `pip install -e .` succeeds; tests pass | COMPLETE |
| Test infrastructure | — | MISSING (F3) | — | No tests | `tests/` unit + integration + security | pytest green in CI | COMPLETE |
| CI workflow | — | MISSING (F3) | — | No `.github/` | Actions workflow | Green run on GitHub | COMPLETE |
| Free-tier / version claims | README.md | UNVERIFIED (F10) | vendor pricing pages | Unsourced claims | Dated, sourced statements or removal | Review | COMPLETE |
| Book reading guides ×4 + research library | — | MISSING | 4 O'Reilly books; papers | Absent | `docs/book-guides/` original guides + verified citations | Spot-check citations | COMPLETE |
| Interview bank (100+ Q&A) + module quizzes | — | MISSING | — | Absent | `resources/` question bank + per-module quizzes | Count + duplication check | COMPLETE |
| Git history / ownership / MIT license | LICENSE, history | COMPLETE | — | — | Preserved as-is | git log unchanged | COMPLETE |

> Validation methods: pytest suites, runnable examples, recorded benchmarks, and link-integrity checks. GitHub Pages was NOT built (explicitly unverified).
