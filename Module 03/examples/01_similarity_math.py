"""Module 03 example: similarity math from scratch (NumPy only).

Run:  python "Module 03/examples/01_similarity_math.py"

Cosine, dot product, and Euclidean distance computed by hand on tiny vectors,
then verified against the library — the "manually verifiable small example"
discipline that Module 09 generalizes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rag_engineering.embeddings import cosine_similarity_matrix  # noqa: E402


def main() -> None:
    print("=" * 70)
    print("MODULE 03 — similarity measures by hand vs library")
    print("=" * 70)

    a = np.array([3.0, 4.0])       # |a| = 5
    b = np.array([4.0, 3.0])       # |b| = 5, dot = 24
    c = np.array([-4.0, -3.0])     # opposite direction to b... actually to a? check below

    dot_ab = float(a @ b)
    cos_ab = dot_ab / (np.linalg.norm(a) * np.linalg.norm(b))
    euc_ab = float(np.linalg.norm(a - b))
    print(f"\na={a.tolist()}  b={b.tolist()}  c={c.tolist()}")
    print(f"dot(a,b)   = {dot_ab}   (3*4 + 4*3 = 24)")
    print(f"cos(a,b)   = {cos_ab:.6f}  (24 / (5*5) = 0.96)")
    print(f"euc(a,b)   = {euc_ab:.6f}  (sqrt(1+1) = 1.4142...)")
    print(f"cos(a,c)   = {float(a @ c) / 25:.6f}  (a·c = 3*(-4)+4*(-3) = -24 -> -0.96)")

    # library check on the same values
    lib = cosine_similarity_matrix(a.reshape(1, -1), np.vstack([b, c]))
    print(f"\nlibrary cosine similarity matrix vs [b, c]: {lib[0].round(6).tolist()}")
    assert abs(lib[0, 0] - cos_ab) < 1e-9, "library mismatch!"
    print("library matches hand computation ✓")

    # rank equivalence under normalization
    print("\n--- normalized vectors: dot == cosine ---")
    an = a / np.linalg.norm(a)
    bn = b / np.linalg.norm(b)
    print(f"dot(a_n, b_n) = {float(an @ bn):.6f} == cos(a, b) = {cos_ab:.6f}")
    assert abs(float(an @ bn) - cos_ab) < 1e-12

    # euclidean vs cosine divergence when magnitudes differ
    print("\n--- when magnitudes differ, cosine and euclidean disagree ---")
    short = np.array([1.0, 0.0])
    long_same_dir = np.array([10.0, 0.0])          # same direction, 10x magnitude
    long_other_dir = np.array([0.0, 10.0])          # orthogonal, same magnitude
    cos_m = cosine_similarity_matrix(short.reshape(1, -1), np.vstack([long_same_dir, long_other_dir]))
    euc_same = np.linalg.norm(short - long_same_dir)
    euc_other = np.linalg.norm(short - long_other_dir)
    print(f"cos(short, long_same)={cos_m[0, 0]:.3f} vs cos(short, orthogonal)={cos_m[0, 1]:.3f}")
    print(f"euc(short, long_same)={euc_same:.3f} vs euc(short, orthogonal)={euc_other:.3f}")
    print("-> cosine: same direction wins regardless of magnitude.")
    print("-> euclidean: the 10x vector is *farther* despite perfect direction match.")
    print("   This is why stores L2-normalize before indexing: ranking must follow direction.")


if __name__ == "__main__":
    main()
