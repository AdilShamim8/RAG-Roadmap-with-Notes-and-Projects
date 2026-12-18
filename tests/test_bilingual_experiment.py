"""Test the bilingual experiment's claims (M03 example 03) hold with the shipped data."""
from __future__ import annotations
from rag_engineering.data import load_bilingual
from rag_engineering.lexicon import BM25, InvertedIndex


def test_bm25_cannot_cross_scripts():
    pairs = load_bilingual()
    index = InvertedIndex()
    for p in pairs:
        index.add(p["id"], p["bn"])
    bm = BM25(index=index)
    hits = sum(1 for p in pairs if (top := bm.search(p["en"], top_k=1)) and top[0][0] == p["id"])
    assert hits <= len(pairs) // 4, f"BM25 cross-lingual matches unexpectedly high: {hits}"


def test_bm25_within_language_works():
    pairs = load_bilingual()
    index = InvertedIndex()
    for p in pairs:
        index.add(p["id"], p["bn"])
    bm = BM25(index=index)
    hits = sum(1 for p in pairs if (top := bm.search(p["bn"], top_k=1)) and top[0][0] == p["id"])
    assert hits >= len(pairs) * 0.8, f"within-language BM25 should mostly hit: {hits}"
