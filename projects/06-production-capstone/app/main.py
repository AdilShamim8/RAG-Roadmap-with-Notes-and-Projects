"""Capstone: Enterprise Knowledge Assistant — FastAPI reference service.

Demonstrates the full curriculum: typed schemas, ingestion, hybrid retrieval,
request-scoped tenant authorization (the F7 fix), extractive generation with
abstention, and health/readiness endpoints. Runs with zero API keys.

Run:  uvicorn app.main:app --reload   (from this directory)
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from rag_engineering.embeddings import HashEmbedder
from rag_engineering.generation import ExtractiveProvider, RagPipeline
from rag_engineering.retrieval import BM25Retriever, HybridRetriever, DenseRetriever
from rag_engineering.schemas import AccessLevel, AnswerStatus
from rag_engineering.security import AuthorizationError, AuthorizedRetrievalService, Principal, TokenAuthenticator
from rag_engineering.stores import InMemoryVectorStore

DEMO_TENANTS = {
    "tenant-a-token": Principal(user_id="alice", tenant="tenant-a", access_level=AccessLevel.PUBLIC),
    "tenant-b-token": Principal(user_id="bob", tenant="tenant-b", access_level=AccessLevel.CONFIDENTIAL),
}
authenticator = TokenAuthenticator(DEMO_TENANTS)
security = HTTPBearer(auto_error=False)


def get_principal(creds: HTTPAuthorizationCredentials | None = Depends(security)) -> Principal:
    """Fail closed: no/unknown token -> 401, never anonymous access."""
    try:
        return authenticator.authenticate(creds.credentials if creds else None)
    except AuthorizationError:
        raise HTTPException(status_code=401, detail="authentication failed")


# --- application state (single process, in-memory; swap store for production) ---
from rag_engineering.schemas import Chunk, DocumentMetadata  # noqa: E402

SEED = [
    ("a-1", "tenant-a", AccessLevel.PUBLIC, "Acme onboarding guide: the wiki lives at wiki.acme.dev and HR questions go to hr@acme.dev."),
    ("a-2", "tenant-a", AccessLevel.CONFIDENTIAL, "Acme confidential: the merger with BetaCorp closes on March 3."),
    ("b-1", "tenant-b", AccessLevel.PUBLIC, "Globex benefits: 25 days of paid leave and a home-office stipend."),
    ("b-2", "tenant-b", AccessLevel.CONFIDENTIAL, "Globex confidential: layoffs are planned for January."),
]


def build_state():
    chunks = [
        Chunk(id=cid, document_id=f"doc-{cid}", content=text, index=0,
              metadata=DocumentMetadata(source=f"corp/{cid}.md", tenant=tenant, access_level=access))
        for cid, tenant, access, text in SEED
    ]
    store = InMemoryVectorStore(HashEmbedder(dimension=128))
    store.upsert(chunks)
    dense = DenseRetriever(store=store)
    lexical = BM25Retriever()
    lexical.add_chunks(chunks)
    hybrid = HybridRetriever(dense=dense, lexical=lexical)
    corpus = {cid: (tenant, access, f"corp/{cid}.md") for cid, tenant, access, _ in SEED}
    service = AuthorizedRetrievalService(hybrid, corpus)
    pipeline = RagPipeline(retriever=hybrid, provider=ExtractiveProvider(min_relevance=0.2))
    return service, pipeline


SERVICE, PIPELINE = build_state()
app = FastAPI(title="RAG Engineering — Enterprise Knowledge Assistant", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok", "service": "rag-capstone", "version": app.version}


@app.get("/ready")
def ready():
    return {"ready": True, "chunks_indexed": SERVICE.retriever.dense.store.count()}


from pydantic import BaseModel, Field  # noqa: E402


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class CitationOut(BaseModel):
    document_id: str
    chunk_id: str
    source: str
    quote: str | None = None


class QueryResponse(BaseModel):
    request_id: str
    status: str
    answer: str | None
    citations: list[CitationOut]
    latency_ms: float


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, principal: Principal = Depends(get_principal)):
    allowed = SERVICE.allowed_chunk_ids(principal)
    result = PIPELINE.run(req.question, allowed_ids=allowed)
    return QueryResponse(
        request_id=result.request_id or uuid.uuid4().hex[:12],
        status=result.status.value,
        answer=result.answer,
        citations=[CitationOut(document_id=c.document_id, chunk_id=c.chunk_id, source=c.source, quote=c.quote)
                   for c in result.citations],
        latency_ms=result.latency_ms,
    )


@app.get("/search")
def search(q: str, top_k: int = 5, principal: Principal = Depends(get_principal)):
    allowed = SERVICE.allowed_chunk_ids(principal)
    results = SERVICE.retrieve(q, principal, top_k=top_k)
    return {"results": [{"chunk_id": rc.chunk.id, "score": rc.score,
                         "source": rc.chunk.metadata.source,
                         "authorized": rc.chunk.id in allowed} for rc in results]}


@app.get("/documents")
def documents(principal: Principal = Depends(get_principal)):
    allowed = SERVICE.allowed_chunk_ids(principal)
    return {"authorized_chunk_ids": sorted(allowed)}
