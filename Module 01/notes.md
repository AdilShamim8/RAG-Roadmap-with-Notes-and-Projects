# Module 01 — Deep-Dive Notes: RAG Fundamentals and Architecture

> These notes extend the module README with the first-principles treatment the standard learning format asks for. The README stays the overview; this file is the deep dive. Everything here is runnable via `examples/`.

## 1. Learning objective

By the end of this module you can explain, from first principles, *why* RAG exists, what each pipeline stage contributes, when RAG is the wrong tool, and you can run a complete framework-free RAG pipeline that answers with citations or abstains.

## 2. Why this topic exists

A language model alone is a **function from text to text**, trained once, frozen afterward. Three consequences drive every design in this curriculum:

1. **Knowledge staleness** — the model cannot know anything published after training.
2. **Hallucination under uncertainty** — asked about something it never learned, it still produces fluent text; fluency is not evidence.
3. **No provenance** — even a correct answer cannot point at its source, which fails audit, compliance, and trust requirements.

RAG's answer is architectural, not parametric: keep the model frozen, and inject relevant evidence at query time.

## 3. First principles: what must be true for RAG to work

Strip away the tooling and four claims must hold:

1. **The answer's evidence exists in the corpus.** RAG retrieves; it does not invent. If the corpus lacks the fact, the correct behavior is abstention.
2. **Retrieval can find it.** Some function — lexical, dense, or hybrid — must rank the evidence near the top for the question's phrasing. This is an information retrieval problem, older than LLMs.
3. **The context fits.** Only a budget of evidence fits the prompt; ranking quality decides what makes the cut.
4. **The generator stays grounded.** Given evidence, the model must use it, not override it. This is a prompt and evaluation problem (and, for untrusted corpora, a security problem — Module 08).

Each module of this roadmap strengthens one of these claims.

## 4. The two-stage architecture

```mermaid
flowchart LR
    subgraph OFFLINE["Offline stage (before any query)"]
        A[Documents] --> B[Parse & normalize]
        B --> C[Chunk]
        C --> D[Embed]
        D --> E[(Index: lexical + vector)]
    end
    subgraph ONLINE["Online stage (per query)"]
        Q[User query] --> R[Retrieve top-k]
        E --> R
        R --> X[Build context within budget]
        X --> G[Generate grounded answer]
        G --> OUT[Answer + citations / abstention]
    end
```

Offline work amortizes: one indexing pass serves millions of queries. Online work is on the critical path: every millisecond of retrieval and generation is user-visible latency. This asymmetry explains most production RAG engineering decisions — precompute aggressively, spend sparingly at query time.

## 5. Retrieval versus generation (who owns which failure)

| Symptom | Likely owner | Where you learn to fix it |
|---|---|---|
| Right evidence, wrong answer | Generation | Module 03 (grounding), Module 09 (faithfulness) |
| No evidence retrieved for a known fact | Retrieval | Modules 04–06 |
| Answer cites chunk that doesn't support it | Both | Module 09 (citation validity) |
| Answer invents facts despite good evidence | Generation | prompt design + abstention tuning |
| Slow answers at scale | Infrastructure | Modules 04, 10 |

Debugging RAG starts by assigning the failure to a stage. The evaluation suite in Module 09 makes this separation measurable.

## 6. RAG vs fine-tuning vs long-context

The honest comparison is scenario arithmetic, not slogans. Run `examples/02_rag_vs_finetuning_decision.py` for a walkthrough with explicit cost assumptions. The condensed decision table:

| Requirement | Fine-tuning | Long-context | RAG |
|---|---|---|---|
| Fresh knowledge (daily) | ❌ retrain per change | ⚠️ re-send corpus | ✅ re-index docs |
| Citations / audit trail | ❌ | ⚠️ implicit | ✅ chunk-level |
| Style / format change | ✅ | ⚠️ prompt-only | ❌ |
| Small corpus, low volume | overkill | ✅ simplest | fine |
| Large corpus, high volume | cost grows with retraining | cost grows with corpus × queries | ✅ cost grows with evidence size |
| Access control per user | hard | ❌ whole context every query | ✅ filter at retrieval |

**When not to use RAG:** when the knowledge is small and stable (stuff it in the prompt), when you need behavior rather than facts (fine-tune), or when retrieval quality on your corpus cannot be made reliable — a bad retriever makes RAG a confident liar with citations.

## 7. Failure modes of naive RAG

- **Retrieval miss** — the evidence exists but ranks below the cut. Fix: hybrid retrieval (M05), reranking (M06).
- **Chunk amputation** — the fact was split across chunks. Fix: chunking strategy (M02).
- **Context dilution** — top-k stuffed everything, key evidence lost in the middle. Fix: budget + ordering (M06).
- **Grounding failure** — model ignores evidence. Fix: prompt structure, faithfulness eval (M09).
- **Abstention failure** — no real evidence, model still answers. Fix: thresholds + abstention training (M09).
- **Permission leak** — retrieval returns documents the user may not see. Fix: request-scoped authorization (M08, M10, `src/rag_engineering/security.py`).

## 8. The minimal implementation

The smallest honest RAG pipeline is ~40 lines (see `examples/01_framework_free_rag.py`): normalize → chunk → embed → cosine rank → context → extract-or-abstain. Frameworks add value at scale (persistence, batching, observability); understanding survives the framework.

## 9. Interview prompts (practice questions, not verified employer questions)

1. "Walk me through what happens between a user's question and the final answer in a RAG system." (Name every stage and its failure mode.)
2. "Your RAG answers are fluent but wrong. How do you debug it?" (Separate retrieval from generation metrics first.)
3. "When would you talk a client out of RAG?" (Stable small knowledge, style goals, no retrieval quality.)
4. "Why does RAG help with citations?" (Evidence has identity: chunk ids → sources.)

## 10. Active recall

- What are the four claims that must hold for RAG to work?
- Why does the offline stage amortize and the online stage not?
- Give one failure owned by retrieval and one owned by generation.
- Name two situations where RAG is the wrong choice.

## 11. References

- Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS. https://arxiv.org/abs/2005.11401 — the original RAG paper.
- This repository: `src/rag_engineering/` (the primitives this module's examples import), `datasets/rag-roadmap-core/` (evaluation corpus).
- Companion notes: the module README (overview level) — this file is the deep dive.
