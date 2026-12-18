# Reading Guide — Hands-On Large Language Models
**Authors:** Jay Alammar & Maarten Grootendorst | **Publisher:** O'Reilly — https://www.oreilly.com/library/view/hands-on-large-language/9781098150952/

## Why it matters for RAG
The mental models of tokens, embeddings, and transformers make every retrieval decision comprehensible. Relevant chapters: 2 (tokens/embeddings), 3 (transformers for retrieval), 8 (semantic search & RAG), 9 (multimodal), 10 (embedding model development).

## Topics mapped to this repo
| Chapter topic | Our lesson |
|---|---|
| Tokens & embeddings (ch. 2) | M03 notes §2, similarity math example |
| Transformers for retrieval (ch. 3) | M03 notes §4 (bi vs cross encoders) |
| Semantic search & RAG (ch. 8) | M01 pipeline, M05 retrieval |
| Multimodal (ch. 9) | M07 notes §6, multimodal example |
| Embedding model development (ch. 10) | M03 notes §5 (contrastive, hard negatives) |

## Original exercises
1. Reproduce our hand-computed cosine/normalization table with your own 2-D vectors.
2. Swap HashEmbedder for sentence-transformers in `build_retrievers`; rerun the retrieval comparison; write up the delta honestly.
3. Fine-tune a small embedder on 20 labeled (query, chunk) pairs with hard negatives; keep train/val/test separate; report on our dataset.

## Follow-up research
Sentence-BERT (Reimers & Gurevych 2019), DPR (Karpukhin et al. 2020), MTEB leaderboard.
