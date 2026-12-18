# Implementation Plan — Phase 0

> Companion to `docs/REPOSITORY_AUDIT.md`. This plan converts each audit finding into scheduled, verifiable work.
> Baseline commit: `904495d28d9afda4ccc5df7880e14329a67433e8` (audit doc added at `6c7d06c`).

## 1. Principles

1. **Preserve first**: existing `Module 01`–`Module 10` paths, README content style, MIT license, and git history stay. We extend, never orphan, incoming links.
2. **Runnable over described**: every advertised capability becomes a file that executes, plus a test where feasible.
3. **Measured over asserted**: benchmarks record hardware, versions, and real output; no invented numbers. Claims that cannot be reproduced are removed or marked as estimates.
4. **Small default stack**: pure Python + NumPy + optional FAISS/Qdrant extras. Nothing in the default path requires a paid API key.
5. **One commit per unit of work**: each commit is self-contained, pushed individually, and leaves the repository green.
6. **Security as a feature**: tenant isolation, request-scoped authorization, and fail-closed retrieval are implemented and regression-tested, not just described.

## 2. Target architecture

```
RAG-Roadmap-with-Notes-and-Projects/
├── README.md                     # rebuilt landing page (accurate links, real quick-start)
├── Module 01..10/                # preserved paths; notes + code + exercises added alongside
├── projects/
│   ├── 01-local-knowledge-assistant/
│   ├── 02-document-ingestion/
│   ├── 03-hybrid-search/
│   ├── 04-multimodal-rag/
│   ├── 05-agentic-rag/
│   └── 06-production-capstone/
├── src/rag_engineering/          # reusable primitives (single source of truth)
├── benchmarks/                   # runner + recorded results (real measurements)
├── datasets/                     # small original datasets + download instructions
├── tests/                        # unit + integration + security regression
├── docs/
│   ├── architecture/
│   ├── book-guides/              # 4 reading guides + research library
│   ├── troubleshooting/
│   ├── REPOSITORY_AUDIT.md
│   ├── IMPLEMENTATION_PLAN.md
│   └── COVERAGE_MATRIX.md
├── resources/
├── .github/workflows/            # CI: tests on push
├── .env.example
├── .gitignore
├── pyproject.toml
├── Dockerfile
├── compose.yaml
├── CONTRIBUTING.md
├── SECURITY.md
└── LICENSE
```

The `src/rag_engineering` package is the single source of truth for chunking, hashing, indexing, retrieval, metrics, and authorization. Module experiments and projects **import** these primitives instead of carrying divergent copies (remediation root-cause for F13).

## 3. Workstreams and remediation mapping

| # | Workstream | Remediation | Order |
|---|---|---|---|
| W1 | Scaffolding: `.gitignore`, `.env.example`, `pyproject.toml`, `CONTRIBUTING.md`, `SECURITY.md`, Dockerfile, `compose.yaml` | F3 | 1 |
| W2 | `src/rag_engineering` core: config, schemas, normalization, chunking, hashing, IDs | F8, F13 | 2 |
| W3 | Vector store layer: in-memory exact + FAISS ANN + persistent store with CRUD/filtering/snapshots | F13 | 3 |
| W4 | Retrieval: keyword, TF-IDF, BM25, dense, hybrid, RRF, MMR, metadata-aware | F13 | 4 |
| W5 | Security core: tenant model, request-scoped authorization, fail-closed retrieval, cache isolation | **F7** | 5 |
| W6 | Evaluation: retrieval metrics (P@k, R@k, MRR, MAP, nDCG@k), generation metrics, eval runner, datasets (50+ questions), RAGAS optional adapter | F4, F10 | 6 |
| W7 | Modules 01–10 content upgrades: each module gets `notes.md` deep-dives, runnable `examples/`, exercises, quizzes | F2, F13 | 7 |
| W8 | Projects 1–6: full implementations with tests | F5 | 8 |
| W9 | Capstone: FastAPI service, typed API, Docker, load/latency benchmark, demo UI | F5 | 9 |
| W10 | Benchmarks: chunking ablation + retrieval comparison with recorded results | F10 | 10 |
| W11 | Book guides + research library (4 books, verified citations) | F10 | 11 |
| W12 | Interview bank (100+ Q&A) + module quizzes | F13 | 12 |
| W13 | README rebuild: real links, real structure, verified quick-start on Linux/macOS/Windows | F1, F2, F6, F11, F12 | 13 |
| W14 | CI: GitHub Actions workflow running the test suite | F3 | 14 |

## 4. Definition of done (per workstream)

- Files exist at the advertised paths and execute without paid services.
- `pytest` passes for every shipped unit/integration/security test.
- Benchmarks record environment (CPU, Python, library versions) and raw results in `benchmarks/results/`.
- Documentation references only files that exist (checked by a link-integrity script).
- Security workstream ships a two-tenant regression test proving lexical + dense + cache isolation and fail-closed behavior.
- Each finding in the audit flips to `COMPLETE` (or documented `BLOCKED`) in `docs/COVERAGE_MATRIX.md`.

## 5. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Book content access is limited | Write original notes only; guides point to publicly available tables of contents and official docs; never paraphrase protected text (per mission §3) |
| Heavy optional dependencies (Qdrant, torch) | Everything optional behind extras: `pip install rag-engineering[faiss,qdrant]`; default install is light |
| Free-tier claims drift | Replace absolute claims with "check vendor pricing page" plus dated observations |
| Large datasets cannot be committed | Ship small original corpora (MIT) + download instructions for BEIR/MTEB |
| Commit cadence (250+) must not break the repo | Each commit is tested locally before push; pushes are individual and sequential |

## 6. Status tracking

Progress is recorded in `docs/COVERAGE_MATRIX.md` with the statuses `COMPLETE` / `PARTIAL` / `MISSING` / `OUTDATED` / `UNVERIFIED` / `BLOCKED`. A topic is only `COMPLETE` when a runnable artifact and a validation method back it.
