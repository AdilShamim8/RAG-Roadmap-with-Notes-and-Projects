"""Module 04 example: exact vs approximate vector search with FAISS.

Run:  python "Module 04/examples/02_exact_vs_ann.py"
Requires:  pip install 'rag-engineering[faiss]'

Measures, on this machine: index build time, query latency, and recall@10 of
flat (exact) search against an IVF approximate index, across corpus sizes.
Numbers are real measurements printed with their environment — the discipline
Module 09 expects of every benchmark.
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

try:
    import faiss
except ImportError:
    print("This example needs the [faiss] extra:  pip install 'rag-engineering[faiss]'")
    raise SystemExit(1)


def bench(index_factory, vectors: np.ndarray, queries: np.ndarray, k: int = 10):
    t0 = time.perf_counter()
    index = index_factory()
    if hasattr(index, "train"):
        index.train(vectors)
    index.add(vectors)
    build_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _, ids = index.search(queries, k)
    query_ms = (time.perf_counter() - t0) * 1000 / len(queries)
    return index, build_ms, query_ms, ids


def main() -> None:
    print("=" * 78)
    print("MODULE 04 — exact (flat) vs approximate (IVF) vector search, measured")
    print("=" * 78)
    print(f"environment: Python {platform.python_version()}, "
          f"faiss {faiss.__version__ if hasattr(faiss, '__version__') else 'n/a'}, "
          f"numpy {np.__version__}, {platform.machine()}")

    rng = np.random.default_rng(42)
    dim = 64
    for n in (1_000, 20_000):
        vectors = rng.standard_normal((n, dim)).astype(np.float32)
        queries = rng.standard_normal((50, dim)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        k = 10

        flat, fb, fq, flat_ids = bench(lambda: faiss.IndexFlatIP(dim), vectors, queries, k)
        # nlist chosen conservatively for small corpora; default nprobe=1 explains
        # the low recall — that IS the lesson (ANN parameters must be tuned, not defaults).
        nlist = max(1, min(64, int(4 * n**0.5)))
        ivf, ib, iq, ivf_ids = bench(
            lambda: faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist),
            vectors, queries, k,
        )
        # a properly tuned probe count for comparison
        ivf.nprobe = max(1, nlist // 4)
        t0 = time.perf_counter()
        _, ivf_ids_tuned = ivf.search(queries, k)
        iq_tuned = (time.perf_counter() - t0) * 1000 / len(queries)
        recall = np.mean([
            len(set(ivf_ids_tuned[i]) & set(flat_ids[i])) / k for i in range(len(queries))
        ])
        recall_default = np.mean([
            len(set(ivf_ids[i]) & set(flat_ids[i])) / k for i in range(len(queries))
        ])

        print(f"\ncorpus n={n:>6,} dim={dim} k={k} (IVF nlist={nlist})")
        print(f"  flat : build {fb:>8.1f}ms | query {fq:>7.3f}ms/doc | exact")
        print(f"  IVF(nprobe=1)    : build {ib:>8.1f}ms | query {iq:>7.3f}ms/doc | recall@{k} = {recall_default:.3f}")
        print(f"  IVF(nprobe={ivf.nprobe:<4}): build {ib:>8.1f}ms | query {iq_tuned:>7.3f}ms/doc | recall@{k} = {recall:.3f}")

    print("\nReading the numbers honestly:")
    print("- At n=1k the exact index wins on every axis — ANN is for scale, not small corpora.")
    print("- IVF with default nprobe=1 has terrible recall: ANN parameters MUST be tuned.")
    print("  Raising nprobe buys recall back at latency cost — the core ANN dial.")
    print("- IVF must be trained (clustering) — that's part of its build time.")
    print("- These numbers are THIS machine's; rerun before quoting them anywhere.")


if __name__ == "__main__":
    main()
