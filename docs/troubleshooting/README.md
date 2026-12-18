# Troubleshooting Guide

| Symptom | Likely cause | First probe | Module |
|---|---|---|---|
| Relevant doc exists but never retrieved | chunk boundary split the fact | read the chunk pair around the boundary | M02 |
| BM25 finds it, dense doesn't | embedder too lexical (or vice versa) | run both branches, compare candidates | M03/M05 |
| Hybrid worse than best branch | branches agree; fusion adds noise | per-question win/loss analysis | M05 |
| Answer cites chunk that doesn't support it | weak grounding/citation validation | citation_validity metric | M09 |
| Fluent but wrong answers | retrieval fine, generation ungrounded | separate retrieval vs generation metrics | M09 |
| System answers unanswerable questions | no abstention threshold (or too low) | sweep min_relevance on labeled set | M01/M09 |
| Cross-tenant document appears | a retrieval branch without the allow-list | run the two-tenant security suite | M08/M10 |
| Deleted doc still returned | index-sync bug (one branch not cleaned) | search by exact id after delete | M02 |
| ANN recall collapsed | default nprobe/efSearch | compare ANN vs flat on fixed queries | M04 |
| Agent loops or never stops | missing budgets/termination | adversarial question, count steps | M08 |
| Embedding cache serves wrong vectors | model/dimension not in key | cache key test | M03 |
| Everything slow at scale | exact scan instead of ANN; no cache | store counters, latency percentiles | M04/M10 |
