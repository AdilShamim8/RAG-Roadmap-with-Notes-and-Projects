# Project 1 — Local Knowledge Assistant (no API key)

**Problem:** answer questions over your own documents, offline, with citations or honest abstention.
**Architecture:** normalize → chunk → embed (HashEmbedder) → hybrid retrieval → extractive answer with citations.
**Run:**
```bash
python "Module 01/examples/01_framework_free_rag.py"   # the complete pipeline
```
Swap CORPUS for your own documents (exercises walk you through it).
**Tests:** `tests/test_generation.py` (answer/abstain/citation contract).
**Evaluation:** abstention correctness + citation validity on 10 questions (Module 01 Exercise 6).
**Common failures & fixes:** retrieval miss → M05 strategies; chunk amputation → M02 chunking; over-answering → min_relevance sweep.
**Extensions:** add a sentence-transformers embedder ([local] extra); add an LLM provider behind GenerationProvider.
**Honesty note:** the default generator is extractive (deterministic quoting) — labeled as such, never claimed as LLM generation.
