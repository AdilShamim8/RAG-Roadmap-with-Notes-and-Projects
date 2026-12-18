# Security Architecture

## The core invariants (enforced by tests/security + capstone tests)
1. Authorization applies to every retrieval branch (lexical + dense + rerank + cache).
2. Filters are request-scoped; shared retriever state is never mutated (F7 fix; concurrency test).
3. Fail closed: unauthenticated -> deny, never anonymous fallback.
4. Permissions derive server-side from the principal; no caller-supplied filters.
5. Cache keys include authorization context.
6. Retrieved documents are untrusted data: delimited, labeled, never executed.
7. Logs redact secrets (redact_for_logging).

## Threat model (RAG-specific)
- Prompt injection via retrieved content -> structural data/instruction separation; scanner for observability.
- Cross-tenant leakage -> request-scoped allow-lists inside stores/retrievers.
- Cache cross-tenant leakage -> authorization-aware keys.
- Secret exposure in logs -> redaction.
- Data egress via agent tools -> explicit tool permissions, web search off by default.

## Production hardening checklist (NOT done in this reference service)
TLS everywhere; OIDC/JWT via a real IdP; secrets manager (never env for prod); rate limiting + WAF; audit log persistence; dependency and container scanning; pen testing; data residency review; retention and deletion workflows; monitoring/alerting on auth failures.

Reference: OWASP Generative AI Security — https://genai.owasp.org/

## Regression suites
- tests/test_security.py — two tenants, concurrency, fail-closed
- projects/06-production-capstone/tests/test_api.py — API-level isolation
