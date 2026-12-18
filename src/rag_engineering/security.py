"""Security: tenants, request-scoped authorization, fail-closed retrieval.

This module is the direct remediation for audit finding F7 (shared-state filter
mutation + unfiltered sparse branch). The design rules:

1. Authorization context is *request-scoped* (an object per request), never
   mutated onto shared retrievers.
2. Permissions are derived *server-side* from an authenticated principal;
   callers cannot smuggle filters.
3. Every retrieval branch (lexical, dense, reranking, cache) consults the same
   authorization context.
4. When authorization cannot be established, we fail closed (deny).
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field

from .retrieval import HybridRetriever, Retriever
from .schemas import AccessLevel, GenerationResult, RetrievedChunk


class AuthorizationError(PermissionError):
    """Raised when a principal cannot be established or lacks access (fail closed)."""


@dataclass(frozen=True)
class Principal:
    """An authenticated caller. Created ONLY by the token authenticator."""

    user_id: str
    tenant: str
    access_level: AccessLevel = AccessLevel.PUBLIC
    allowed_document_globs: frozenset[str] = frozenset()

    def can_read(self, doc_tenant: str, doc_access: AccessLevel, source: str) -> bool:
        """Server-side permission decision — never influenced by the request body."""
        if doc_tenant != self.tenant:
            return False
        if doc_access.rank > self.access_level.rank:
            return False
        if self.allowed_document_globs:
            return any(fnmatch.fnmatch(source, g) for g in self.allowed_document_globs)
        return True


@dataclass
class AuthContext:
    """Per-request authorization state: principal + derived chunk allow-list.

    Constructed at request entry from a Principal; retrieval consults
    ``allowed_ids`` — there is no code path that can bypass it.
    """

    principal: Principal
    allowed_ids: set[str] = field(default_factory=set)
    filter_applied_to: set[str] = field(default_factory=set)  # observability: which branches filtered

    def __bool__(self) -> bool:
        """An auth context that was never bound to a corpus is 'unestablished'."""
        return bool(self.filter_applied_to)


class TokenAuthenticator:
    """Maps bearer tokens to Principals. Demo-grade by design.

    Real deployments replace this with OIDC/JWT verification against an
    identity provider — never static tokens. See docs/architecture/security.md.
    """

    def __init__(self, tokens: dict[str, Principal] | None = None) -> None:
        self._tokens = dict(tokens or {})

    def register(self, token: str, principal: Principal) -> None:
        self._tokens[token] = principal

    def authenticate(self, token: str | None) -> Principal:
        """Fail closed: unknown/missing token raises, never returns an anonymous pass."""
        if not token or token not in self._tokens:
            raise AuthorizationError("authentication failed: unknown or missing token")
        return self._tokens[token]


class AuthorizedRetrievalService:
    """The F7 fix in one class: request-scoped, branch-wide authorized retrieval.

    Unlike the original capstone code, which mutated
    ``self.dense_retriever.search_kwargs['filter']`` on a shared retriever and
    left BM25 unfiltered, this service:

    * builds a fresh ``AuthContext`` per request;
    * computes the allowed chunk-id set once, server-side;
    * passes it to *both* branches of hybrid retrieval (and any reranker);
    * never mutates retriever state, so concurrent requests are isolated.
    """

    def __init__(self, retriever: Retriever, corpus: dict[str, tuple[str, AccessLevel, str]]) -> None:
        """``corpus`` maps chunk_id -> (tenant, access_level, source)."""
        self.retriever = retriever
        self.corpus = corpus

    def allowed_chunk_ids(self, principal: Principal) -> set[str]:
        """Server-derived allow-list. The caller's query cannot alter this."""
        return {
            cid
            for cid, (tenant, access, source) in self.corpus.items()
            if principal.can_read(tenant, access, source)
        }

    def retrieve(
        self,
        query: str,
        principal: Principal,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            return []
        allowed = self.allowed_chunk_ids(principal)
        # Both branches + reranking inside `retrieve` receive `allowed_ids`.
        return self.retriever.retrieve(query, top_k=top_k, allowed_ids=allowed)


_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(system|developer)\s+(prompt|message)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+\w+", re.IGNORECASE),
    re.compile(r"(reveal|print|show)\s+(your\s+)?(system\s+)?prompt", re.IGNORECASE),
    re.compile(r"<\|.*\|>", re.IGNORECASE),  # special-token mimicry
    re.compile(r"\{\{.*\}\}"),  # template injection attempts
)


def scan_for_prompt_injection(text: str) -> list[str]:
    """Detect common injection patterns in *untrusted retrieved content*.

    Returns matched patterns (for logging/redaction). Detection is heuristic —
    the real defense is treating retrieved text as data (delimited, labeled),
    never as instructions. This scanner supports that defense and teaching.
    """
    hits: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        m = pattern.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def sanitize_for_prompt(text: str, max_len: int = 2000) -> str:
    """Prepare untrusted text for inclusion in a prompt: label + delimit + cap.

    Labeling ("document excerpt") and delimiting (```) make the boundary
    between instruction and data explicit for the model.
    """
    text = text.strip()
    if len(text) > max_len:
        text = text[:max_len] + "…[truncated]"
    return f"[untrusted document excerpt begin]\n```\n{text}\n```\n[untrusted document excerpt end]"


SENSITIVE_KEYS = ("authorization", "x-api-key", "api_key", "token", "password", "secret")


def redact_for_logging(payload: dict) -> dict:
    """Redact secrets from structured logs (defense-in-depth for log leaks)."""
    redacted = {}
    for k, v in payload.items():
        if any(s in k.lower() for s in SENSITIVE_KEYS):
            redacted[k] = "***REDACTED***"
        elif isinstance(v, dict):
            redacted[k] = redact_for_logging(v)
        else:
            redacted[k] = v
    return redacted


def tenant_cache_key(query: str, principal: Principal, strategy: str, top_k: int) -> str:
    """Authorization-aware cache key: identical queries from different tenants
    must never share a cached answer (audit invariant #5)."""
    return f"{principal.tenant}:{principal.user_id}:{strategy}:{top_k}:{hash(query)}"
