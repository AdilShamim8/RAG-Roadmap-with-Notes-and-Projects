# Contributing to RAG-Roadmap-with-Notes-and-Projects

Thank you for considering a contribution! This repository is both a curriculum and a working codebase, so contributions fall into two buckets: **content** (notes, diagrams, exercises) and **code** (the `src/rag_engineering` package, projects, tests, benchmarks).

## Getting started

```bash
# 1. Fork, then clone your fork
git clone https://github.com/<your-username>/RAG-Roadmap-with-Notes-and-Projects.git
cd RAG-Roadmap-with-Notes-and-Projects

# 2. Create a virtual environment (Python 3.10+)
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# 3. Install in editable mode with dev tools
pip install -e ".[dev]"

# 4. Verify the test suite passes before you change anything
pytest
```

No API key is required for the default path. Optional extras (`.[faiss]`, `.[local]`, `.[api]`, `.[qdrant]`, `.[ragas]`) enable heavier features.

## Making changes

1. **Open an issue first** for anything larger than a typo fix, so we can agree on the approach.
2. **Create a branch** from `main`: `git checkout -b feat/my-feature`.
3. **Keep commits focused** — one logical change per commit, with a clear message (`feat:`, `fix:`, `docs:`, `test:`, `bench:` prefixes).
4. **Add or update tests** for any behavior change in `src/` or `projects/`. The suite must stay green.
5. **Run the checks locally**:

```bash
pytest                 # all tests
ruff check src tests   # lint
```

6. **Update documentation** if you add, move, or rename files — the README and module notes must only reference files that actually exist.

## Content guidelines

- Original material only. Do not paste book excerpts, publisher figures, or proprietary code. Cite the source that inspired a section instead.
- Teach the concept first, the framework second. Minimal runnable examples before abstractions.
- Every lesson should follow the standard format: objective → why it exists → first-principles explanation → implementation → failure modes → exercise → references.
- Use Mermaid for diagrams; keep them readable in both light and dark themes.
- Measured claims (latency, quality, cost) must come from the `benchmarks/` runners and record the environment; do not invent numbers.

## Security-relevant contributions

Changes touching ingestion, retrieval, authorization, or the API must include tests. In particular:

- Authorization must apply to **every** retrieval branch (lexical and dense).
- Retrieval filters must be **request-scoped**, never mutated on shared objects.
- The system must **fail closed** when authorization cannot be established.

See `SECURITY.md` for reporting vulnerabilities.

## Pull requests

- One PR per logical change; describe what and why.
- PRs that fix an audit finding should reference it (`docs/REPOSITORY_AUDIT.md` F-number).
- A maintainer will review; CI must pass before merge.

## Code of conduct

Be respectful and constructive. We are all here to learn retrieval engineering.

## License

By contributing, you agree that your contributions are licensed under the MIT License (see `LICENSE`).

## Dev loop
`pytest -q` (root) and `pytest projects/06-production-capstone/tests -q` must both be green before push; CI runs the same.
