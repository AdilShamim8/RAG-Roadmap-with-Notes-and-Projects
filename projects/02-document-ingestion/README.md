# Project 2 — Metadata-Aware Ingestion Pipeline

**Problem:** ingest a changing document set idempotently, with provenance, dedup flags, updates, and deletes.
**Implementation:** `src/rag_engineering/ingestion.py` (persistent state, both-branch sync).
**Run:** `python "Module 02/examples/01_ingestion_pipeline.py"`
**Tests:** `tests/test_ingestion.py` (idempotency, updates, deletion sync, duplicate provenance, all chunkers).
**Evaluation:** exercise 5's 3×3×2 matrix (steps × facts × retrievers) — all green required.
**Common failures:** stale answers (update path), ghost results (delete path), duplicate explosion (no skip-unchanged).
**Extensions:** batch embedding adapter; file watcher; multi-tenant ingest API.
