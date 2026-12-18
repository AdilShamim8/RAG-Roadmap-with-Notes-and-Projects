# Datasets

## rag-roadmap-core/ (original, MIT)
- `questions.json` — 50 evaluation questions across 9 categories (exact, semantic, multi-document, multi-hop, unanswerable, contradictory, distracting, source-sensitive, permission-isolation), with qrels, difficulty, and reference answers.
- `corpus.json` — 50 chunks with tenant/access metadata backing the questions (integrity-tested).
- `bilingual.json` — 12 English/Bengali parallel pairs for the Module 03 cross-lingual experiment.

## Public benchmarks (download, not committed)
- BEIR — https://github.com/beir-cellar/beir (check each sub-dataset's license)
- MTEB — https://github.com/embeddings-benchmark/mteb
Large or restricted datasets are never committed; download instructions only.

## Integrity guarantees
qrels ↔ corpus consistency, unanswerable-empty-qrels, category coverage, and unique ids are enforced by tests/test_datasets.py.
