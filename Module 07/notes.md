# Module 07 — Deep-Dive Notes: Advanced RAG Architectures

> Overview in the README; this deep dive adds what the audit found missing (multimodal, F6), separates research architectures from educational adaptations, and grounds everything in runnable examples.

## 1. Learning objective

Understand each advanced architecture at the level of *what problem it solves and what it costs*, distinguish published research systems from simplified teaching adaptations, and implement framework-free versions of the core mechanisms (RAG fusion, HyDE-style transformations, corrective fallback, graph traversal, multimodal fusion).

## 2. Research architectures vs educational adaptations (the honesty table)

The original papers propose *trained components*; the adaptations you meet in tutorials (and in this repo) replace training with prompting. Both are legitimate — but they must not be confused:

| Architecture | Original paper proposes | Common educational adaptation | What's lost |
|---|---|---|---|
| RAG (Lewis 2020) | trained retriever + generator, joint marginalization | frozen retriever + prompted LLM | learned query-document alignment |
| Self-RAG (Asai 2023) | **trained reflection tokens** the model emits | prompt the model to self-assess relevance/support | calibrated self-critique (a prompted check is not a trained token) |
| CRAG (Yan 2024) | retrieval evaluator (trained) + web-search corrective step | heuristic grading + fallback branches | evaluator quality |
| GraphRAG (Microsoft 2024) | LLM-extracted entity graph + community summaries | hand-built or rule-extracted triples | coverage and entity resolution quality |
| HyDE (Gao 2022) | zero-shot, no relevance labels needed | same, with any instruct LLM | little — this one transfers cleanly |

**Rule enforced in this repo:** a prompt-based self-check is described as a *prompt-based self-check*, never as "Self-RAG". See the module README's project notes for the same discipline.

## 3. RAG Fusion and HyDE (recap from M05–M06, in architecture terms)

- **RAG Fusion** = multi-query + RRF, an *architecture-level* pattern: generate query variants, retrieve per variant, fuse. Our `Module 06/examples/01` implements it framework-free.
- **HyDE** = embed the hypothetical answer. Zero-training elegance; hallucination risk measured, not assumed. `Module 06` notes §3.

## 4. Corrective RAG: the fallback pattern

CRAG's durable idea is a **decision point after retrieval** with three branches:

```mermaid
flowchart LR
    R[Retrieved chunks] --> G{Grade evidence}
    G -- correct --> C[Use as context]
    G -- ambiguous --> RW[Rewrite query + retry once]
    G -- incorrect --> F[Fallback: alternate source<br/>or abstention]
    RW --> R2[Retrieve again]
    R2 --> G
```

The web-search branch in the original paper is **disabled by default** in our materials — sending user queries to external services is a privacy decision, not a default (see the security notes). The corrective *pattern* (grade → branch → bounded retry → abstain) is implemented in `Module 08`'s workflow with explicit budget limits.

## 5. GraphRAG: when traversal beats embedding

`examples/01_graph_rag.py` shows the core contrast on a 4-hop question ("which year were the notes describing the machine designed by Ada's collaborator published?"):

- **Graph traversal answers by construction**: ada → babbage → engine → notes → 1843. The path *is* the derivation, and each hop is auditable.
- **Vector retrieval on the same knowledge** matched the notes chunk (which contains "published in 1843") but only because our tiny corpus put the fact in one sentence — dilute the corpus and that luck runs out. Multi-hop questions fail on chunk retrieval precisely because the answer spans chunks.

**The trade:** graph construction cost (entity extraction, relation extraction, dedup — LLM calls per document) versus query-time power (multi-hop, aggregation, temporal reasoning). Temporal relationships (`works_at` with validity intervals) are graphs' home turf. Production notes: entity resolution (is "Ada" = "Lovelace"?) is the hard part; hybrid vector+graph retrieval (vector to find entry entities, graph to expand) is the pragmatic middle.

## 6. Multimodal RAG (completing F6)

`examples/02_multimodal_retrieval.py` implements the architecture:

1. **Per-modality representations** — text passages; tables (row-structure preserved as text: fine for lookup, weak for aggregation); images (caption/OCR text surrogates here; CLIP-style pixel embeddings with the `[local]` extra — the fusion code is unchanged either way).
2. **Per-modality retrieval** then **RRF fusion** across modalities.
3. **Modality-aware citations** — evidence locators differ per modality (`page=4#table=1`, `#figure=1`), and provenance must carry the modality because "where is the evidence" has a different grammar for a chart than a paragraph.

PDF-page retrieval (retrieve the *page* rather than the chunk) falls out of the same pattern: a page is just a multi-modality container with its own locator.

## 7. Failure modes

| Symptom | Cause | Probe |
|---|---|---|
| Self-check always passes | prompted grader is agreeable | calibrate on labeled good/bad evidence sets |
| Graph answers wrong entity | entity resolution failed ("Ada" ≠ "Lovelace") | inspect node merges |
| Multimodal citations ambiguous | locators missing modality | citation validity check per modality |
| Corrective loop never terminates | no retry budget | count retrievals per request (bounded in M08) |
| Web fallback leaks private queries | external service enabled silently | default-off + explicit config (our policy) |

## 8. Exercises and quiz

`exercises.md` (six, including a grader-calibration exercise and an entity-resolution autopsy) and `quiz.md`.

## 9. References

- Lewis et al. (2020). *RAG*. https://arxiv.org/abs/2005.11401
- Asai et al. (2023). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*. https://arxiv.org/abs/2310.11511
- Yan et al. (2024). *Corrective Retrieval Augmented Generation*. https://arxiv.org/abs/2401.15884
- Edge et al. (2024) *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*. https://arxiv.org/abs/2404.16130
- Gao et al. (2022). *HyDE*. https://arxiv.org/abs/2212.10496
- Radford et al. (2021). *CLIP* (image-text joint embeddings). https://arxiv.org/abs/2103.00020
