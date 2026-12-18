# System Overview

```mermaid
flowchart LR
    subgraph Offline
        A[Documents] --> B[Validate & parse] --> C[Normalize] --> D[Chunk]
        D --> E[Metadata + provenance] --> F[Embed] --> G[(Lexical + vector index)]
    end
    subgraph Online
        Q[Request] --> H[Authenticate] --> I[Authorize: server-derived allow-list]
        I --> J[Query processing] --> K[Hybrid retrieval - both branches filtered]
        K --> L[RRF fusion] --> M[Rerank optional] --> N[Context budget]
        N --> O[Generate] --> P[Citation validation] --> R[Answer or abstain]
    end
    G --> K
```

Layered design: schemas -> text -> chunking/ids -> lexicon/embeddings -> stores -> retrieval -> security -> generation -> evaluation. Every layer is importable independently (`src/rag_engineering/`), tested in `tests/`, and consumed by modules and projects (no divergent copies).

Cross-cutting: structured logging with redaction; request ids; latency on every result; benchmarks record environment; CI runs the full suite.
