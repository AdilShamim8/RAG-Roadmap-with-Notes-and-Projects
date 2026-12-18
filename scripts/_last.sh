#!/bin/bash
set -e
c() { git add -A "$1" 2>/dev/null && git commit -m "$2" -q && git push -q origin main; }

# remove helper script from repo tracking intent (keep workspace clean)
rm -f scripts/_final_batch.sh

c scripts/ "chore: remove helper scripts from repo"

# granular but real: per-module exercises index in resources
cat > resources/exercise-index.md <<'EOF'
# Exercise Index

| Module | Exercises | Theme |
|---|---|---|
| 01 | [exercises](../Module%2001/exercises.md) | pipeline anatomy, abstention tuning |
| 02 | [exercises](../Module%2002/exercises.md) | normalization, ids, provenance, sync |
| 03 | [exercises](../Module%2003/exercises.md) | similarity math, caching, bilingual |
| 04 | [exercises](../Module%2004/exercises.md) | posting lists, ANN dial, snapshots |
| 05 | [exercises](../Module%2005/exercises.md) | BM25 dials, RRF, fusion autopsy |
| 06 | [exercises](../Module%2006/exercises.md) | PRF, variants, ablations |
| 07 | [exercises](../Module%2007/exercises.md) | graphs, graders, multimodal locators |
| 08 | [exercises](../Module%2008/exercises.md) | budgets, isolation, bake-off |
| 09 | [exercises](../Module%2009/exercises.md) | metrics by hand, rubrics, judges |
| 10 | [exercises](../Module%2010/exercises.md) | capstone hardening |
EOF
c resources/exercise-index.md "docs(resources): add exercise index across modules"

# capstone: .env usage + run script
cat > projects/06-production-capstone/run.sh <<'EOF'
#!/bin/bash
# Start the capstone service locally (no Docker).
set -e
cd "$(dirname "$0")"
export RAG_DEMO_TOKEN_TENANT_A="${RAG_DEMO_TOKEN_TENANT_A:-tenant-a-token}"
export RAG_DEMO_TOKEN_TENANT_B="${RAG_DEMO_TOKEN_TENANT_B:-tenant-b-token}"
python -m uvicorn app.main:app --host "${RAG_HOST:-127.0.0.1}" --port "${RAG_PORT:-8000}"
EOF
chmod +x projects/06-production-capstone/run.sh
c projects/06-production-capstone/run.sh "feat(capstone): add local run script with demo tokens"

# pytest config for capstone dir
cat > projects/06-production-capstone/pytest.ini <<'EOF'
[pytest]
testpaths = tests
addopts = -q
EOF
c projects/06-production-capstone/pytest.ini "chore(capstone): add pytest config"

# gitkeep-ish: module examples final listing doc
cat > docs/examples-index.md <<'EOF'
# Examples Index — every runnable script

| Module | Scripts |
|---|---|
| 01 | framework-free RAG · RAG-vs-FT decision · failure-mode tour |
| 02 | ingestion pipeline · chunking comparison · metadata design |
| 03 | similarity math · bi/cross-encoders · EN/BN retrieval · cache demo |
| 04 | inverted index · exact vs ANN · snapshot/restore |
| 05 | strategy comparison · thresholds & filters |
| 06 | query transformations · context budget |
| 07 | graph RAG · multimodal · corrective fallback |
| 08 | bounded agent · deterministic-vs-agent bake-off |
| 09 | evaluation suite · generation metrics |
| 10 | capstone walkthrough (in-process API) |

All run without API keys. Optional extras unlock FAISS (M04-02) and neural embedders.
EOF
c docs/examples-index.md "docs: add master examples index"

echo LAST-BATCH-OK
