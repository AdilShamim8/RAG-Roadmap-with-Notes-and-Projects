"""Tests for stable identifiers and hashing."""

from __future__ import annotations

from rag_engineering.ids import chunk_id, content_hash, document_id, short_hash


def test_content_hash_deterministic():
    assert content_hash("hello") == content_hash("hello")


def test_content_hash_differs_for_different_text():
    assert content_hash("hello") != content_hash("hello ")


def test_content_hash_hex_and_bounded():
    h = content_hash("x" * 10000)
    assert len(h) == 16
    int(h, 16)  # valid hex


def test_document_id_stable_across_content_change():
    # Document identity binds to source; updates replace, not duplicate.
    assert document_id("docs/a.md", "v1") == document_id("docs/a.md", "v2")


def test_document_id_differs_by_source():
    assert document_id("docs/a.md", "x") != document_id("docs/b.md", "x")


def test_chunk_id_position_sensitive():
    d = document_id("s", "c")
    assert chunk_id(d, 0, "text") != chunk_id(d, 1, "text")


def test_chunk_id_content_sensitive():
    d = document_id("s", "c")
    assert chunk_id(d, 0, "old text") != chunk_id(d, 0, "new text")


def test_chunk_id_parseable_roundtrip():
    d = document_id("s", "c")
    cid = chunk_id(d, 3, "abc")
    assert cid.startswith(d + ":c3:")


def test_short_hash_lengths():
    assert len(short_hash("abc")) == 8
    assert len(short_hash("abc", 12)) == 12
