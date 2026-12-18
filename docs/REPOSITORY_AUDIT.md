# Repository Audit — Phase 0

> Audit date: 2026-12-18
> Auditor: Repository maintainer (automated end-to-end pass)
> Starting commit SHA: `904495d28d9afda4ccc5df7880e14329a67433e8`
> Working tree status at start: **clean** (no uncommitted user changes; nothing discarded)
> Branch: `main` (single branch, linear history, owner: Adil Shamim)
> Open pull requests: **none** (verified via GitHub API)
> License: MIT (verified in `LICENSE`)

## 1. Inventory of tracked files (complete)

The repository contains **12 tracked files** — one root README, ten module READMEs, and the license. There is no code, no notebooks, no tests, no configuration, and no CI.

```
LICENSE
README.md                       (1,500 lines)
Module 01/README.md             ( 811 lines)
Module 02/README.md             (1,991 lines)
Module 03/README.md             (1,768 lines)
Module 04/README.md             (1,955 lines)
Module 05/README.md             (2,070 lines)
Module 06/README.md             (1,849 lines)
Module 07/README.md             (2,021 lines)
Module 08/README.md             (1,798 lines)
Module 09/README.md             (1,640 lines)
Module 10/README.md             (2,206 lines)
```

Total: ~19,600 lines of Markdown prose with embedded code snippets. No `.py`, `.ipynb`, `.toml`, `.yaml`, or `.env` files are tracked.

## 2. Verified findings

Each finding below was verified directly against the repository contents, not assumed from the task brief. Statuses use the audit vocabulary: `COMPLETE`, `PARTIAL`, `MISSING`, `OUTDATED`, `UNVERIFIED`, `BLOCKED`.

### F1 — Placeholder repository URLs (`YOUR_USERNAME`) — OUTDATED

The root README contains **6 occurrences** of `YOUR_USERNAME` (badge links at lines 11–14, clone command at line 1057, and elsewhere). These produce dead links (`https://github.com/YOUR_USERNAME/RAG-Roadmap` returns 404 — the only dead external link found out of 43 unique links checked).

### F2 — Advertised directory structure does not exist — OUTDATED / MISSING

The README "Project Structure" section advertises `module_01_fundamentals/` … `module_10_capstone/` with dozens of `.ipynb` notebooks (`01_what_is_rag.ipynb`, `02_chroma_basics.ipynb`, etc.). **None of these files or directories exist.** The real layout is `Module 01/` … `Module 10/`, each containing only a README. 10+ nonexistent paths are advertised.

### F3 — No dependency, environment, or test infrastructure — MISSING

There is no `pyproject.toml`, no `requirements*.txt`, no `.env.example`, no `.gitignore`, no `tests/` directory, no `pytest` configuration, no `.github/` directory, no CI workflow, no Dockerfile, and no `CONTRIBUTING.md` or `SECURITY.md` (the README's "PRs Welcome" badge links to a nonexistent `CONTRIBUTING.md`).

### F4 — Module 09 lacks a runnable evaluation suite — PARTIAL

Module 09 explains the five RAGAS metrics well (1,640 lines), but contains only inline snippets. There is no separately runnable evaluation suite, no eval dataset, no metrics implementation, no results file, and no evaluation runner. RAGAS snippets are unversioned.

### F5 — Module 10 lacks a standalone production application — PARTIAL

Module 10 contains capstone *specifications* and inline code snippets (an ingestion class, a `HybridRetriever`, a LangGraph agent sketch), but no standalone runnable application, no API service, no tests, and no deployment artifacts.

### F6 — Multimodal RAG unfinished — MISSING

The root README marks "Multimodal RAG … *(coming soon)*". `grep -i multimodal` over `Module 07/README.md` returns **zero** matches — the topic is entirely absent from the module, not merely unfinished.

### F7 — Shared-state filter mutation + unfiltered sparse branch (access-control defect) — OUTDATED (defect)

In Module 10's `HybridRetriever.retrieve()`:

```python
if filters:
    self.dense_retriever.search_kwargs["filter"] = filters   # mutates SHARED config
try:
    results = self.retriever.invoke(query)
except Exception:
    return self.dense_retriever.invoke(query)[:self.k_final] # fallback keeps stale filter
```

Three defects, verified by reading the code:

1. **Concurrent-request isolation**: the filter is written into the retriever's shared configuration rather than passed per request. Two concurrent requests with different tenant filters can interleave, so tenant A can receive tenant B's documents (or B's filter).
2. **Stale filter leakage**: once set, the filter persists on the shared retriever for all later calls that pass no filter, and remains active on the exception-path fallback.
3. **Unfiltered sparse branch**: the BM25 sparse retriever in the ensemble is **never filtered at all** — the ensemble merges unfiltered lexical results into the final answer, so tenant isolation fails even without a race.

**Remediation** (implemented in this transformation): request-scoped authorization applied to *every* retrieval branch (lexical and dense), server-derived filters (callers can never supply arbitrary filters), authorization-aware cache keys, and fail-closed behavior with regression tests using two isolated tenants.

### F8 — In-memory duplicate tracking without persistence — PARTIAL

Module 02's ingestion examples hash content with MD5 and track duplicates in process memory (a `seen` set / vectorstore lookup). There is no persistent ingestion state, no explicit deletion path, no update-with-provenance handling, and duplicate content can erase distinct source provenance (same text from two different sources is treated as one). Incremental re-runs re-index everything.

### F9 — Outdated LangChain / RAGAS interfaces — OUTDATED

- `from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever` and `from langchain.retrievers.document_compressors import ...` appear in the root README and Modules 05, 06, 07, and 10 (**30+ occurrences**). These import paths were restructured across LangChain 0.2 → 1.x (retrievers moved to `langchain_community` / `langchain_classic` packages).
- RAGAS examples (`from ragas import evaluate`, metric imports) are unversioned; RAGAS changed its dataset API between 0.1 and 0.2 (`EvaluationDataset`, `SingleTurnSample`). The repo pins nothing, so the snippets' compatibility is unverified.
- `OpenAIEmbeddings()` is used as the default embedding in Module 02/10 examples with no key-free alternative, contradicting the free-start promise.

### F10 — Unverifiable claims without evidence — UNVERIFIED

Claims found with no reproducible evidence or citation: "Qdrant Cloud 1 GB free forever", "Pinecone 100K vectors" free tier, "LangChain v1.2.x", "LangGraph v1.1.10", "Weaviate 14-day free cloud trial", and a "Last Updated June 2026" badge (future-dated relative to the audit). Free tiers and versions change frequently; each must be either verified against the vendor's current documentation or replaced with version-neutral, dated language.

### F11 — Broken README anchors — OUTDATED

Four table-of-contents anchors point at headings that do not exist: `#-overview`, `#-module-10--capstone-project-with-deployment`, `#-code-examples`, `#-license`.

### F12 — Inconsistent module naming — OUTDATED

The TOC uses short names ("Module 4 — Vector Stores") while module files use longer titles ("Module 04 — Search Infrastructure…"). The README also mixes "Module 1" and "Module 01" numbering styles.

### F13 — Documentation-only repository — PARTIAL (global)

Every module is documentation plus snippets. There is no runnable software, no experiment, no benchmark with recorded results, and no test. Nothing executes, so nothing can fail — which also means nothing is verified.

### F14 — Links otherwise healthy — COMPLETE

Of 43 unique external links across all READMEs, only the `YOUR_USERNAME` links are dead. Key references (LangChain docs, Qdrant docs, RAGAS docs, arXiv papers) resolve correctly.

### F15 — Git history and ownership — COMPLETE (preserved)

History is linear and owned by Adil Shamim (`157037615+AdilShamim8@users.noreply.github.com`). The MIT license is present. **Both are preserved**; all new commits are authored under the same identity, and no history is rewritten.

## 3. Link check summary

| Check | Result |
|---|---|
| Unique external links scanned | 43 |
| Dead links | 1 (`YOUR_USERNAME/RAG-Roadmap`, 404) |
| Broken internal anchors | 4 (`#-overview`, `#-module-10--capstone-project-with-deployment`, `#-code-examples`, `#-license`) |
| Advertised-but-missing files | 50+ (all `module_XX_*/**.ipynb` paths) |

## 4. What is good and must be preserved

- Clear module narrative and progressive difficulty; the teaching voice is friendly and consistent.
- Module 09's metric explanations (faithfulness, answer relevance, context precision/recall, noise sensitivity) are conceptually sound.
- Module 10's capstone specification is ambitious and mostly aligned with production concerns.
- Honest "why this matters" framing throughout; good tables and analogies.
- MIT license and clean, linear history under the owner's identity.

## 5. Audit verdict

The repository is a **documentation skeleton**: well-written notes advertising a curriculum that does not yet exist as software. The transformation plan in `docs/IMPLEMENTATION_PLAN.md` turns each advertised capability into runnable, tested, measured reality while preserving the existing materials, paths, history, and license.

---

*Follow the implementation status of every finding in `docs/COVERAGE_MATRIX.md`.*

## 6. Remediation status

All findings F1–F15 remediated in this transformation (see CHANGELOG.md and docs/COVERAGE_MATRIX.md). F7 and F8 are enforced by regression tests (tests/test_security.py, tests/test_ingestion.py) and the capstone API suite.
