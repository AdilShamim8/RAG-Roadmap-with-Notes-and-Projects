# Module 10 — Quiz (8 questions)

**1.** Why does `/query` return a status field instead of only an answer?
**2.** What does `get_principal` do on a missing token, and why is that the only acceptable behavior?
**3.** Which original audit defect does the capstone's retrieval layer fix, and how?
**4.** Why is the in-memory store acceptable here and not in production?
**5.** What must cache keys include, and what attack does that prevent?
**6.** Health vs readiness: what does each answer, and when is a service "healthy but not ready"?
**7.** Name three hardening steps before any real deployment.
**8.** Why do the API tests run without any API key?

<details><summary>Answers</summary>
**1.** The contract distinguishes answered/abstained/error — abstention is a first-class outcome, not an empty string.
**2.** 401 (fail closed). Falling back to anonymous access turns an auth outage into a data breach.
**3.** F7: shared-state filter mutation + unfiltered sparse branch → request-scoped allow-lists applied inside every retriever, concurrency-tested.
**4.** Single-process teaching demo; production needs persistence, replication, and concurrent-safe stores (Qdrant/pgvector).
**5.** Tenant + user + strategy + query. Prevents one tenant's cached answer being served to another (cache cross-tenant leak).
**6.** Health: is the process alive? Readiness: can it serve (index loaded, deps reachable)? Alive-but-not-ready during index warm-up.
**7.** Any of: TLS, real IdP (OIDC/JWT), rate limiting, audit logging, dependency scanning, pen testing, secret management.
**8.** Generation is extractive and retrieval is deterministic — the default stack requires no paid provider (a design requirement from the master plan).
</details>
