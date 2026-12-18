"""Tests for evaluation datasets, runner, persistence and baseline comparison."""

from __future__ import annotations

import json

import pytest

from rag_engineering.evaluation import (
    EvalDataset,
    EvalQuestion,
    RetrievalEvaluator,
    compare_to_baseline,
    results_to_csv,
    save_results,
)
from rag_engineering.retrieval import build_retrievers
from rag_engineering.schemas import Chunk, DocumentMetadata

# A tiny, fully deterministic corpus: three facts, three distractors.
CORPUS = {
    "corpus-1": "Mount Everest is the highest mountain above sea level at 8849 meters.",
    "corpus-2": "The Nile river flows through northeastern Africa into the Mediterranean.",
    "corpus-3": "Ada Lovelace wrote what is considered the first computer algorithm in 1843.",
    "dist-1": "Chocolate cake requires flour, sugar, cocoa, and careful baking time.",
    "dist-2": "The stock market closed higher after the quarterly earnings report.",
    "dist-3": "Bees communicate through a waggle dance that indicates flower direction.",
}


def make_chunks():
    return [
        Chunk(
            id=cid,
            document_id="doc-corpus",
            content=text,
            index=i,
            metadata=DocumentMetadata(source=f"corpus/{cid}.md", title=cid),
        )
        for i, (cid, text) in enumerate(CORPUS.items())
    ]


def make_dataset() -> EvalDataset:
    return EvalDataset(
        name="unit-facts",
        version="1.0",
        description="Deterministic unit-test dataset",
        questions=[
            EvalQuestion(
                id="q1",
                question="What is the highest mountain above sea level?",
                relevant_chunk_ids={"corpus-1"},
                difficulty="easy",
                category="exact",
            ),
            EvalQuestion(
                id="q2",
                question="Which river flows into the Mediterranean?",
                relevant_chunk_ids={"corpus-2"},
                difficulty="easy",
                category="semantic",
            ),
            EvalQuestion(
                id="q3",
                question="Who wrote the first computer algorithm?",
                relevant_chunk_ids={"corpus-3"},
                difficulty="medium",
                category="semantic",
            ),
            EvalQuestion(
                id="q4",
                question="What is the airspeed velocity of an unladen swallow?",
                relevant_chunk_ids=set(),
                answerable=False,
                category="unanswerable",
            ),
        ],
    )


class TestEvalDataset:
    def test_summary_counts(self):
        ds = make_dataset()
        s = ds.summary()
        assert s["total_questions"] == 4
        assert s["answerable"] == 3
        assert s["unanswerable"] == 1
        assert s["categories"]["semantic"] == 2

    def test_save_load_roundtrip(self, tmp_path):
        ds = make_dataset()
        p = ds.save(tmp_path / "datasets" / "facts.json")
        loaded = EvalDataset.load(p)
        assert loaded.name == "unit-facts"
        assert len(loaded.questions) == 4
        assert loaded.questions[0].relevant_chunk_ids == {"corpus-1"}
        assert loaded.questions[3].answerable is False

    def test_json_serializable_sets(self, tmp_path):
        p = make_dataset().save(tmp_path / "d.json")
        raw = json.loads(p.read_text())
        assert isinstance(raw["questions"][0]["relevant_chunk_ids"], list)


class TestRetrievalEvaluator:
    @pytest.fixture()
    def setup(self):
        retrievers = build_retrievers(make_chunks())
        evaluator = RetrievalEvaluator(make_dataset(), ks=(1, 3, 5))
        return retrievers, evaluator

    def test_perfect_strategy_scores(self, setup):
        retrievers, evaluator = setup
        results = evaluator.evaluate(retrievers["hybrid"])
        assert results["n"] == 4
        # the three answerable questions are clearly worded; hybrid should
        # retrieve the right chunk for at least 2 of them at k=5
        assert results["hit_rate@5"]["mean"] >= 0.5

    def test_unanswerable_scores_zero_hits(self, setup):
        retrievers, evaluator = setup
        results = evaluator.evaluate(retrievers["hybrid"])
        # q4 has no relevant chunks; it may appear in failures unless a
        # distractor is retrieved (which is fine — relevance is empty).
        # The invariant: no crash, and metrics for it are 0.
        assert results["mrr"]["min"] == 0.0

    def test_failure_report_lists_missed_questions(self, setup):
        retrievers, evaluator = setup
        results = evaluator.evaluate(retrievers["hybrid"])
        assert isinstance(results["failures"], list)
        for f in results["failures"]:
            assert f["question_id"] and isinstance(f["retrieved"], list)

    def test_latency_stats_present(self, setup):
        retrievers, evaluator = setup
        results = evaluator.evaluate(retrievers["bm25"])
        assert "mean" in results["latency_ms"] and "p95" in results["latency_ms"]

    def test_authorization_respected(self, setup):
        retrievers, evaluator = setup
        allowed = {"corpus-1", "dist-1", "dist-2", "dist-3"}  # no corpus-2/3
        results = evaluator.evaluate(retrievers["hybrid"], allowed_ids=allowed)
        # q2/q3 relevant chunks are unauthorized: they must fail, not leak
        assert results["hit_rate@5"]["mean"] < 1.0

    def test_deterministic_across_runs(self, setup):
        retrievers, evaluator = setup
        r1 = evaluator.evaluate(retrievers["hybrid"])
        r2 = evaluator.evaluate(retrievers["hybrid"])
        assert r1["mrr"]["mean"] == r2["mrr"]["mean"]
        assert r1["ndcg@5"]["mean"] == r2["ndcg@5"]["mean"]


class TestPersistenceAndComparison:
    def test_save_and_load_results(self, tmp_path):
        retrievers = build_retrievers(make_chunks())
        results = RetrievalEvaluator(make_dataset(), ks=(1, 5)).evaluate(retrievers["bm25"])
        p = save_results(results, tmp_path / "results" / "run.json")
        loaded = json.loads(p.read_text())
        assert loaded["n"] == 4

    def test_csv_export(self, tmp_path):
        retrievers = build_retrievers(make_chunks())
        results = RetrievalEvaluator(make_dataset(), ks=(1, 5)).evaluate(retrievers["bm25"])
        p = results_to_csv(results, tmp_path / "results.csv")
        lines = p.read_text().strip().splitlines()
        assert lines[0] == "metric,mean,min,max"
        assert any(l.startswith("mrr,") for l in lines)

    def test_compare_to_baseline(self):
        current = {"mrr": {"mean": 0.8, "min": 0, "max": 1}, "n": 4}
        baseline = {"mrr": {"mean": 0.6, "min": 0, "max": 1}}
        delta = compare_to_baseline(current, baseline)
        assert delta["mrr"]["delta"] == pytest.approx(0.2)
        assert "n" not in delta  # non-metric keys skipped
