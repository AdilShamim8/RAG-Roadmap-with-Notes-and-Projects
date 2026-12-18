# Security Policy

## Supported versions

The repository is a learning curriculum plus a reference capstone. Security fixes target the latest `main` branch only.

## Scope

The reference application in `projects/06-production-capstone/` and the `src/rag_engineering` package are **teaching artifacts**. They demonstrate security *patterns* — tenant isolation, request-scoped authorization, fail-closed retrieval, input validation, prompt-injection resistance — but they are **not hardened production services** and must not be described as such. See `docs/architecture/security.md` for the known remaining risks and the hardening steps a real deployment would need (secrets management, TLS, WAF, audit trails, dependency scanning, pen-testing).

## Reporting a vulnerability

Please report vulnerabilities privately:

1. Open a GitHub **security advisory** on this repository (Report a vulnerability), or
2. Email the maintainer via the GitHub profile at https://github.com/AdilShamim8.

Please include:

- A description of the issue and its impact.
- Steps or a proof of concept to reproduce it.
- Affected file paths or endpoints.
- Any suggested mitigation.

You should receive a response within a few days. Please avoid opening public issues for exploitable problems.

## Security requirements for code changes

Any change that touches ingestion, retrieval, authorization, or the API must respect these invariants (they are enforced by the regression tests in `tests/security/`):

1. **Authorization applies to every retrieval branch** — lexical and dense alike. A filter on only one branch is a cross-tenant leak.
2. **Retrieval filters are request-scoped.** Never mutate shared retriever configuration; concurrent requests must be isolated.
3. **Fail closed.** If a caller's identity or permissions cannot be established, return an error — never fall back to unfiltered retrieval.
4. **Callers cannot grant themselves access** through arbitrary metadata filters; permissions are derived server-side.
5. **Cache keys include the authorization context**, so cached answers never cross tenant boundaries.
6. **Retrieved documents are untrusted data**, never instructions: prompts delimit and label retrieved content, and tool permissions are explicit.
7. **Logs are redacted**: no tokens, keys, or unauthorized document content.

## Attribution

The security design follows the OWASP Generative AI Security guidance: https://genai.owasp.org/

## Coordinated disclosure
Please allow up to 90 days for a fix before public disclosure.
