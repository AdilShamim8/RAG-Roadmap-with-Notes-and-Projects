"""Evaluation datasets and the evaluation runner (Module 09 core).

Design goals from the master task:
* versioned datasets with stable ids
* deterministic retrieval tests (no LLM needed)
* CSV + JSON results, aggregate and per-example
* comparison against previous baselines
* failure-category reporting
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from .metrics import (
    average_precision,
    hit_rate,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from .schemas import Chunk, RetrievedChunk


class EvalQuestion(BaseModel):
    """One evaluation question with relevance judgments (qrels)."""

    id: str
    question: str
    relevant_chunk_ids: set[str] = Field(default_factory=set)
    difficulty: str = "medium"  # easy | medium | hard
    category: str = "semantic"
    answerable: bool = True
    reference_answer: str | None = None
    notes: str | None = None


class EvalDataset(BaseModel):
    """A versioned collection of questions plus its corpus provenance."""

    name: str
    version: str
    description: str = ""
    questions: list[EvalQuestion] = Field(default_factory=list)

    def by_category(self) -> dict[str, list[EvalQuestion]]:
        out: dict[str, list[EvalQuestion]] = {}
        for q in self.questions:
            out.setdefault(q.category, []).append(q)
        return out

    def summary(self) -> dict:
        cats = self.by_category()
        return {
            "name": self.name,
            "version": self.version,
            "total_questions": len(self.questions),
            "categories": {c: len(qs) for c, qs in sorted(cats.items())},
            "answerable": sum(1 for q in self.questions if q.answerable),
            "unanswerable": sum(1 for q in self.questions if not q.answerable),
        }

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.loads(self.model_dump_json())
        for q in payload["questions"]:  # sets are not JSON
            q["relevant_chunk_ids"] = sorted(q["relevant_chunk_ids"])
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "EvalDataset":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)


@dataclass
class RetrievalRunResult:
    """Per-question raw outcome, kept for failure analysis."""

    question_id: str
    retrieved_ids: list[str]
    relevant_ids: set[str]
    metrics: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0


class RetrievalEvaluator:
    """Deterministic retrieval evaluation: strategies in, metrics out.

    No generation, no LLM, no API keys — retrieval quality only. This is the
    "component-level" half of Module 09's evaluation story.
    """

    def __init__(self, dataset: EvalDataset, ks: tuple[int, ...] = (1, 3, 5, 10)) -> None:
        self.dataset = dataset
        self.ks = ks

    def evaluate(self, retriever, allowed_ids: set[str] | None = None) -> dict:
        runs: list[RetrievalRunResult] = []
        for q in self.dataset.questions:
            start = time.perf_counter()
            results: list[RetrievedChunk] = retriever.retrieve(
                q.question, top_k=max(self.ks), allowed_ids=allowed_ids
            )
            latency = (time.perf_counter() - start) * 1000
            retrieved_ids = [rc.chunk.id for rc in results]
            m = {
                f"precision@{k}": precision_at_k(retrieved_ids, q.relevant_chunk_ids, k)
                for k in self.ks
            }
            m.update(
                {f"recall@{k}": recall_at_k(retrieved_ids, q.relevant_chunk_ids, k) for k in self.ks}
            )
            m.update(
                {f"hit_rate@{k}": hit_rate(retrieved_ids, q.relevant_chunk_ids, k) for k in self.ks}
            )
            m["mrr"] = reciprocal_rank(retrieved_ids, q.relevant_chunk_ids)
            m["map"] = average_precision(retrieved_ids, q.relevant_chunk_ids)
            m["ndcg@5"] = ndcg_at_k(
                retrieved_ids, {cid: 1.0 for cid in q.relevant_chunk_ids}, 5
            )
            runs.append(
                RetrievalRunResult(
                    question_id=q.id,
                    retrieved_ids=retrieved_ids,
                    relevant_ids=q.relevant_chunk_ids,
                    metrics=m,
                    latency_ms=latency,
                )
            )
        return self._aggregate(runs)

    def _aggregate(self, runs: list[RetrievalRunResult]) -> dict:
        if not runs:
            return {"n": 0}
        metric_names = runs[0].metrics.keys()
        agg: dict = {"n": len(runs)}
        for name in metric_names:
            values = [r.metrics[name] for r in runs]
            agg[name] = {
                "mean": round(statistics.fmean(values), 4),
                "min": round(min(values), 4),
                "max": round(max(values), 4),
            }
        latencies = [r.latency_ms for r in runs]
        agg["latency_ms"] = {
            "mean": round(statistics.fmean(latencies), 3),
            "p50": round(statistics.median(latencies), 3),
            "p95": round(sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)], 3),
        }
        # failure report: questions with zero hits at the deepest k
        deepest = f"hit_rate@{max(self.ks)}"
        agg["failures"] = [
            {
                "question_id": r.question_id,
                "relevant": sorted(r.relevant_ids),
                "retrieved": r.retrieved_ids[:10],
            }
            for r in runs
            if r.metrics.get(deepest, 0.0) == 0.0
        ]
        return agg


def save_results(results: dict, path: str | Path) -> Path:
    """Persist a results dict as JSON (aggregate + meta for later comparison)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def results_to_csv(results: dict, path: str | Path) -> Path:
    """Flatten aggregate results into one CSV row per metric."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean", "min", "max"])
        for name, vals in results.items():
            if isinstance(vals, dict) and "mean" in vals:
                writer.writerow([name, vals["mean"], vals.get("min", ""), vals.get("max", "")])
    return path


def compare_to_baseline(current: dict, baseline: dict) -> dict:
    """Delta report: current vs previous baseline for every shared metric."""
    deltas = {}
    for name, vals in current.items():
        if isinstance(vals, dict) and "mean" in vals and name in baseline:
            base_mean = baseline[name].get("mean")
            if base_mean is not None:
                deltas[name] = {
                    "current": vals["mean"],
                    "baseline": base_mean,
                    "delta": round(vals["mean"] - base_mean, 4),
                }
    return deltas


def build_corpus_from_dataset(chunks: list[Chunk]) -> list[Chunk]:
    """Identity helper: dataset corpora are plain chunk lists (documented contract)."""
    return chunks
