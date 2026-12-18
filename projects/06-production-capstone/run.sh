#!/bin/bash
# Start the capstone service locally (no Docker).
set -e
cd "$(dirname "$0")"
export RAG_DEMO_TOKEN_TENANT_A="${RAG_DEMO_TOKEN_TENANT_A:-tenant-a-token}"
export RAG_DEMO_TOKEN_TENANT_B="${RAG_DEMO_TOKEN_TENANT_B:-tenant-b-token}"
python -m uvicorn app.main:app --host "${RAG_HOST:-127.0.0.1}" --port "${RAG_PORT:-8000}"
