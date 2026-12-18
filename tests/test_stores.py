"""Tests for vector stores: CRUD, authorization filtering, persistence, snapshots."""

from __future__ import annotations

import json

import numpy as np
import pytest

from rag_engineering.embeddings import HashEmbedder
from rag_engineering.schemas import Chunk, DocumentMetadata
from rag_engineering.stores import FaissVectorStore, InMemoryVectorStore, PersistentVectorStore


def make_chunk(cid: str, content: str, tenant: str = "public", doc: str = "doc-1") -> Chunk:
    return Chunk(
        id=cid,
        document_id=doc,
        content=content,
        index=0,
        metadata=DocumentMetadata(source=f"src/{cid}", tenant=tenant),
    )


TENANT_A = {f"a-{i}" for i in range(5)}
TENANT_B = {f"b-{i}" for i in range(5)}
ALL_CHUNKS = [
    make_chunk(f"a-{i}", f"alpha content number {i} about search", tenant="tenant-a")
    for i in range(5)
] + [
    make_chunk(f"b-{i}", f"beta content number {i} about cooking", tenant="tenant-b")
    for i in range(5)
]


@pytest.fixture()
def store():
    s = InMemoryVectorStore(HashEmbedder(dimension=128))
    s.upsert(ALL_CHUNKS)
    return s


class TestInMemoryStore:
    def test_upsert_and_count(self, store):
        assert store.count() == 10
        assert store.count(TENANT_A) == 5

    def test_search_returns_top_k(self, store):
        results = store.search("alpha content search", top_k=3)
        assert len(results) == 3
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_respects_authorization(self, store):
        results = store.search("content about", top_k=10, allowed_ids=TENANT_A)
        assert results, "authorized search must find tenant A content"
        for chunk, _ in results:
            assert chunk.id in TENANT_A
            assert chunk.metadata.tenant == "tenant-a"

    def test_empty_allowlist_returns_nothing(self, store):
        assert store.search("anything", top_k=5, allowed_ids=set()) == []

    def test_delete(self, store):
        assert store.delete(["a-0", "missing"]) == 1
        assert store.count() == 9

    def test_upsert_replaces_same_id(self, store):
        updated = make_chunk("a-0", "totally new content about databases")
        store.upsert([updated])
        assert store.count() == 10  # replaced, not appended
        found = store.search("databases", top_k=10, allowed_ids={"a-0"})
        assert found and found[0][0].id == "a-0"


class TestPersistentStore:
    def test_roundtrip_after_restart(self, tmp_path):
        p = tmp_path / "store.json"
        s1 = PersistentVectorStore(p, HashEmbedder(dimension=64))
        s1.upsert([make_chunk("x-1", "durable content about indexes")])
        # simulate restart: brand-new instance, same path
        s2 = PersistentVectorStore(p, HashEmbedder(dimension=64))
        assert s2.count() == 1
        hits = s2.search("durable indexes")
        assert hits and hits[0][0].id == "x-1"

    def test_delete_is_durable(self, tmp_path):
        p = tmp_path / "store.json"
        PersistentVectorStore(p, HashEmbedder(dimension=64)).upsert(
            [make_chunk("x-1", "one"), make_chunk("x-2", "two")]
        )
        s2 = PersistentVectorStore(p, HashEmbedder(dimension=64))
        s2.delete(["x-1"])
        s3 = PersistentVectorStore(p, HashEmbedder(dimension=64))
        assert s3.count() == 1

    def test_snapshot_restore(self, tmp_path):
        p = tmp_path / "store.json"
        s = PersistentVectorStore(p, HashEmbedder(dimension=64))
        s.upsert([make_chunk("x-1", "original content")])
        snap = s.snapshot(tmp_path / "snapshots" / "s1.json")
        # mutate after snapshot
        s.upsert([make_chunk("x-2", "second content")])
        s.delete(["x-1"])
        assert s.count() == 1
        # restore point-in-time copy
        s.restore(snap)
        assert s.count() == 1
        assert s.search("original")[0][0].id == "x-1"

    def test_dimension_mismatch_refuses_load(self, tmp_path):
        p = tmp_path / "store.json"
        PersistentVectorStore(p, HashEmbedder(dimension=64)).upsert([make_chunk("x-1", "t")])
        with pytest.raises(ValueError, match="re-index required"):
            PersistentVectorStore(p, HashEmbedder(dimension=128))

    def test_atomic_commit_no_tmp_left_behind(self, tmp_path):
        p = tmp_path / "store.json"
        s = PersistentVectorStore(p, HashEmbedder(dimension=64))
        s.upsert([make_chunk("x-1", "t")])
        assert not (tmp_path / "store.tmp").exists()
        data = json.loads(p.read_text())
        assert data["version"] == 1 and data["dimension"] == 64


@pytest.mark.skipif(
    pytest.importorskip("faiss", reason="faiss not installed") is None, reason="unreachable"
)
class TestFaissStore:
    def test_same_interface_and_quality(self):
        emb = HashEmbedder(dimension=64)
        chunks = [make_chunk(f"f-{i}", f"faiss content {i} about vectors") for i in range(20)]
        flat = InMemoryVectorStore(emb)
        flat.upsert(chunks)
        faiss_store = FaissVectorStore(emb)
        faiss_store.upsert(chunks)
        q = "faiss content about vectors"
        a = flat.search(q, top_k=5)
        b = faiss_store.search(q, top_k=5)
        # scores must match (both exact inner product on the same vectors)
        assert np.allclose([s for _, s in a], [s for _, s in b], atol=1e-5)
        # ids may tie-break differently when scores tie; assert top-2 agreement
        assert [c.id for c, _ in a][:2] == [c.id for c, _ in b][:2]

    def test_authorization_applies_to_faiss_too(self):
        emb = HashEmbedder(dimension=64)
        chunks = (
            [make_chunk(f"pub-{i}", f"public info {i}", tenant="public") for i in range(5)]
            + [make_chunk(f"sec-{i}", f"secret info {i}", tenant="secure") for i in range(5)]
        )
        s = FaissVectorStore(emb)
        s.upsert(chunks)
        results = s.search("info", top_k=10, allowed_ids={f"pub-{i}" for i in range(5)})
        assert results
        assert all(c.metadata.tenant == "public" for c, _ in results)
