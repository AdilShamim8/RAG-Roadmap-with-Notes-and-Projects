# Benchmarks

Runners record their environment and results into `results/` — rerun before quoting numbers elsewhere.

| Harness | What it measures | Recorded result |
|---|---|---|
| `retrieval_comparison.py` | BM25/dense/hybrid/rerank/MMR on the 50-question dataset | `results/retrieval_comparison.json` |
| `chunking_ablation.py` | recall@5 / MRR / latency across chunk sizes and overlap | `results/chunking_ablation.json` |

**Caveat (stated on every artifact):** recorded numbers use the deterministic HashEmbedder (a lexical baseline) so they run keyless; they are honestly labeled as such. For semantic-scale numbers, rerun with `pip install 'rag-engineering[local]'` and `SentenceTransformerEmbedder`.

## Reproduction
Each results JSON embeds its environment (Python, numpy, machine). Rerun the harness on your hardware before quoting numbers.
