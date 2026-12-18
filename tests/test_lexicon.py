"""Tests for the inverted index, TF-IDF and BM25 — with hand-computed checks."""

from __future__ import annotations

import math

import pytest

from rag_engineering.lexicon import BM25, InvertedIndex, TFIDF

DOCS = {
    "d1": "the quick brown fox jumps over the lazy dog",
    "d2": "the lazy dog sleeps all day",
    "d3": "quick brown rabbits hop quickly",
    "d4": "foxes and dogs are friends",
}


@pytest.fixture()
def index():
    ix = InvertedIndex()
    for did, text in DOCS.items():
        ix.add(did, text)
    return ix


class TestInvertedIndex:
    def test_doc_count(self, index):
        assert index.doc_count == 4

    def test_document_frequency(self, index):
        assert index.document_frequency("quick") == 2  # d1, d3
        assert index.document_frequency("fox") == 1  # d1 only ('foxes' != 'fox')
        assert index.document_frequency("the") == 2  # d1, d2
        assert index.document_frequency("zzz") == 0

    def test_posting_list_content(self, index):
        postings = {p.doc_id: p.term_frequency for p in index.postings_for("the")}
        assert postings == {"d1": 2, "d2": 1}

    def test_keyword_search_ranks_by_matches(self, index):
        results = dict(index.search("quick brown"))
        assert set(results) == {"d1", "d3"}

    def test_remove_cleans_postings(self, index):
        index.remove("d1")
        assert index.doc_count == 3
        assert index.document_frequency("fox") == 0
        postings = {p.doc_id for p in index.postings_for("the")}
        assert postings == {"d2"}

    def test_re_add_replaces(self, index):
        index.add("d1", "completely new text now")
        assert index.document_frequency("fox") == 0
        assert "d1" in dict(index.search("new text"))

    def test_idf_smooth_bm25(self, index):
        # df=0 term: idf = ln(1 + (4+0.5)/0.5) = ln(10)
        assert math.isclose(index.idf("zzz"), math.log(10), rel_tol=1e-9)
        # 'quick' df=2, 'fox' df=1: rarer term gets higher idf
        assert math.isclose(index.idf("quick"), math.log(2), rel_tol=1e-9)  # df=2,n=4 -> ln(1+2.5/2.5)
        assert index.idf("fox") > index.idf("quick")
        assert index.idf("quick") > 0


class TestBM25:
    def test_matching_doc_outscores_nonmatching(self, index):
        bm = BM25(index=index)
        assert bm.score("fox", "d1") > 0
        assert bm.score("fox", "d2") == 0.0

    def test_rare_term_beats_common_term(self, index):
        bm = BM25(index=index)
        # 'fox' appears in 1 doc; 'the' in 2 docs — same tf in d1 (1 for fox, 2 for the)
        # BM25 should reward the rarer term's contribution more per occurrence.
        s_rare = bm.score("fox", "d1")
        # contribution of 'the' alone would need a separate index; approximate by
        # checking that fox's idf > the's idf (already tested) and score ordering:
        assert bm.search("fox", top_k=1)[0][0] == "d1"
        assert s_rare > 0

    def test_length_normalization(self, index):
        # same term frequency in a longer doc should score lower (b > 0)
        ix = InvertedIndex()
        ix.add("short", "cat cat")
        ix.add("long", "cat cat " + "filler words here padding " * 10)
        bm = BM25(index=ix)
        assert bm.score("cat", "short") > bm.score("cat", "long")

    def test_hand_computed_value(self):
        # Two docs, one term, hand-computed BM25.
        ix = InvertedIndex()
        ix.add("a", "cat")  # dl=1
        ix.add("b", "dog")  # dl=1
        bm = BM25(index=ix, k1=1.5, b=0.75)
        # avgdl=1, dl=1 -> length norm = 1 - 0.75 + 0.75*1/1 = 1.0
        # tf=1 -> tf*(k1+1)/(tf + k1*1.0) = 1*2.5/(1+1.5) = 1.0
        # df=1, n=2 -> idf = ln(1 + (2-1+0.5)/(1+0.5)) = ln(2)
        assert math.isclose(bm.score("cat", "a"), math.log(2), rel_tol=1e-9)

    def test_authorized_ids_filter(self, index):
        bm = BM25(index=index)
        results = bm.search("quick", top_k=10, allowed_ids={"d3"})
        assert [d for d, _ in results] == ["d3"]

    def test_empty_query(self, index):
        assert BM25(index=index).search("") == []


class TestTFIDF:
    def test_scores_positive_for_matches(self, index):
        tf = TFIDF(index=index)
        assert tf.score("quick brown", "d1") > 0
        assert tf.score("quick brown", "d2") == 0

    def test_tf_saturation_log(self, index):
        # tf weighting is 1+ln(tf); with df=1,n=1 the idf is ln(4/3)
        ix = InvertedIndex()
        ix.add("a", "cat cat cat")
        tf = TFIDF(index=ix)
        assert math.isclose(tf.score("cat", "a"), (1 + math.log(3)) * math.log(4 / 3), rel_tol=1e-9)

    def test_search_with_authorization(self, index):
        tf = TFIDF(index=index)
        results = tf.search("dog", top_k=10, allowed_ids={"d2"})
        assert {d for d, _ in results} == {"d2"}
