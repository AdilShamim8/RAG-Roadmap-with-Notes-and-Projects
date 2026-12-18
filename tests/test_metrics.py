"""Tests for evaluation metrics — every value hand-computed and verifiable."""

from __future__ import annotations

import math

import pytest

from rag_engineering.metrics import (
    abstention_correctness,
    answer_correctness_simple,
    average_precision,
    citation_coverage,
    citation_validity,
    faithfulness_token_check,
    hit_rate,
    mean_average_precision,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_engineering.schemas import Citation


class TestPrecisionRecall:
    def test_precision_at_k_hand(self):
        # retrieved: [a, b, c], relevant: {b, c, d}
        # P@2 = |{b}| / 2 = 0.5
        assert precision_at_k(["a", "b", "c"], {"b", "c", "d"}, k=2) == pytest.approx(0.5)

    def test_precision_at_k_perfect(self):
        assert precision_at_k(["a", "b"], {"a", "b"}, k=2) == 1.0

    def test_precision_empty_retrieval(self):
        assert precision_at_k([], {"a"}) == 0.0

    def test_recall_at_k_hand(self):
        # R@2 = |{b}| / |{b,c,d}| = 1/3
        assert recall_at_k(["a", "b", "c"], {"b", "c", "d"}, k=2) == pytest.approx(1 / 3)

    def test_recall_full(self):
        assert recall_at_k(["a", "b", "c"], {"a", "b", "c"}) == 1.0

    def test_recall_empty_gold(self):
        assert recall_at_k(["a"], set()) == 0.0

    def test_hit_rate(self):
        assert hit_rate(["x", "b"], {"b"}) == 1.0
        assert hit_rate(["x", "y"], {"b"}, k=2) == 0.0
        assert hit_rate(["a", "b"], {"c"}, k=1) == 0.0  # k truncates first


class TestMRR:
    def test_reciprocal_rank_hand(self):
        # first relevant at position 3 -> 1/3
        assert reciprocal_rank(["x", "y", "r"], {"r"}) == pytest.approx(1 / 3)

    def test_reciprocal_rank_top(self):
        assert reciprocal_rank(["r", "x"], {"r"}) == 1.0

    def test_reciprocal_rank_miss(self):
        assert reciprocal_rank(["x", "y"], {"r"}) == 0.0

    def test_mrr_hand(self):
        # runs: first relevant at ranks 1, 2, 4 -> (1 + 1/2 + 1/4)/3
        mrr = mean_reciprocal_rank(
            [["a", "b"], ["c", "a"], ["d", "e", "f", "a"]],
            [{"a"}, {"a"}, {"a"}],
        )
        assert mrr == pytest.approx((1 + 0.5 + 0.25) / 3)

    def test_misaligned_inputs_raise(self):
        with pytest.raises(ValueError):
            mean_reciprocal_rank([["a"]], [{"a"}, {"b"}])


class TestMAP:
    def test_average_precision_hand(self):
        # retrieved: [a, b, c, d], relevant: {a, c}
        # AP = (P@1 + P@3) / 2 = (1/1 + 2/3) / 2
        assert average_precision(["a", "b", "c", "d"], {"a", "c"}) == pytest.approx((1 + 2 / 3) / 2)

    def test_average_precision_perfect(self):
        assert average_precision(["a", "b"], {"a", "b"}) == 1.0

    def test_average_precision_missing_relevant_penalized(self):
        # only one of two relevant found: max AP = 1/2
        assert average_precision(["a", "x"], {"a", "b"}) == pytest.approx(0.5)

    def test_map_hand(self):
        ap1 = (1 + 2 / 3) / 2  # from test above
        ap2 = 0.5
        map_ = mean_average_precision(
            [["a", "b", "c", "d"], ["a", "x"]], [{"a", "c"}, {"a", "b"}]
        )
        assert map_ == pytest.approx((ap1 + ap2) / 2)


class TestNDCG:
    def test_perfect_ranking(self):
        rel = {"a": 3, "b": 2, "c": 1}
        assert ndcg_at_k(["a", "b", "c"], rel, k=3) == pytest.approx(1.0)

    def test_hand_computed(self):
        # retrieved: [b, a], relevance: a=3, b=1
        # DCG = (2^1-1)/log2(2) + (2^3-1)/log2(3) = 1 + 7/1.585 = 5.415
        # IDCG = (2^3-1)/log2(2) + (2^1-1)/log2(3) = 7 + 0.631 = 7.631
        dcg = 1 / 1 + 7 / math.log2(3)
        idcg = 7 / 1 + 1 / math.log2(3)
        assert ndcg_at_k(["b", "a"], {"a": 3, "b": 1}) == pytest.approx(dcg / idcg)

    def test_unretrieved_relevance_ignored(self):
        # relevance entries for docs never retrieved only raise the ideal,
        # correctly lowering nDCG
        assert ndcg_at_k(["b"], {"a": 3, "b": 1}) < ndcg_at_k(["b"], {"b": 1})

    def test_all_zero_relevance(self):
        assert ndcg_at_k(["a", "b"], {"a": 0, "b": 0}) == 0.0


class TestGenerationMetrics:
    def test_token_f1_identical(self):
        assert answer_correctness_simple("the cat sat", "the cat sat") == 1.0

    def test_token_f1_partial(self):
        # pred: "cat sat", gold: "the cat sat"
        # p = 2/2, r = 2/3, f1 = 2*(2/3)/(1+2/3) = 0.8
        assert answer_correctness_simple("cat sat", "the cat sat") == pytest.approx(0.8)

    def test_token_f1_disjoint(self):
        assert answer_correctness_simple("dog ran", "the cat sat") == 0.0

    def test_faithfulness_supported(self):
        assert faithfulness_token_check("the cat sat", ["the cat sat on the mat"]) == 1.0

    def test_faithfulness_partial(self):
        # 2 of 3 answer tokens ('the', 'cat') appear in the evidence
        assert faithfulness_token_check("the cat flew", ["the cat sat"]) == pytest.approx(2 / 3)

    def test_faithfulness_empty_answer(self):
        assert faithfulness_token_check("", ["evidence"]) == 0.0


class TestCitations:
    def test_validity_all_valid(self):
        cites = [Citation(document_id="d", chunk_id="c1", source="s"), Citation(document_id="d", chunk_id="c2", source="s")]
        assert citation_validity(cites, {"c1", "c2"}) == 1.0

    def test_validity_one_fabricated(self):
        cites = [
            Citation(document_id="d", chunk_id="c1", source="s"),
            Citation(document_id="d", chunk_id="FAKE", source="s"),
        ]
        assert citation_validity(cites, {"c1"}) == 0.5

    def test_validity_no_citations(self):
        assert citation_validity([], {"c1"}) == 0.0

    def test_coverage(self):
        cites = [Citation(document_id="d", chunk_id="c1", source="s")]
        assert citation_coverage(cites, {"c1", "c2", "c3"}) == pytest.approx(1 / 3)

    def test_coverage_empty_evidence(self):
        assert citation_coverage([], set()) == 0.0


class TestAbstention:
    def test_correct_behaviors_score_one(self):
        assert abstention_correctness(answered=False, answerable=False) == 1.0
        assert abstention_correctness(answered=True, answerable=True) == 1.0

    def test_incorrect_behaviors_score_zero(self):
        assert abstention_correctness(answered=True, answerable=False) == 0.0
        assert abstention_correctness(answered=False, answerable=True) == 0.0
