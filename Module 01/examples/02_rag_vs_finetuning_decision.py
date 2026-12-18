"""Module 01 example: RAG vs fine-tuning vs long-context — a decision demo.

Run:  python "Module 01/examples/02_rag_vs_finetuning_decision.py"

The decision is not ideology; it is arithmetic plus requirements. This script
works through three concrete scenarios with real numbers so the trade-offs
become visible instead of slogan-like.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


@dataclass
class Scenario:
    name: str
    knowledge_change_freq: str
    need_citations: bool
    need_style_change: bool
    corpus_tokens: int
    queries_per_day: int


@dataclass
class CostModel:
    """Plain-number cost model (deliberately simple; swap in real prices).

    Assumptions are printed with the result — a cost claim without its
    assumptions is marketing, not engineering.
    """

    reindex_cost_per_million_tokens: float = 0.10  # embedding cost, $/M tokens
    finetune_cost_per_run: float = 50.0  # small model, one run, $
    context_cost_per_million_tokens: float = 0.15  # long-context input, $/M tokens
    retrieval_context_tokens_per_query: int = 2_000  # RAG sends only top-k evidence
    long_context_tokens_per_query: int = 100_000  # stuff the whole small corpus in


def recommend(s: Scenario, c: CostModel) -> str:
    reasons = []
    if s.knowledge_change_freq in ("daily", "hourly"):
        reasons.append("knowledge changes too fast for training runs -> RAG")
    if s.need_citations:
        reasons.append("citations require retrievable evidence -> RAG")
    if s.need_style_change and not s.need_citations and s.knowledge_change_freq == "rarely":
        reasons.append("pure behavior change -> fine-tuning fits")
    if s.queries_per_day > 10_000 and s.corpus_tokens < 200_000:
        reasons.append("small corpus + high volume: measure long-context vs RAG cost (both viable)")
    if not reasons:
        reasons.append("no strong signal: start with RAG, measure, revisit")
    return "; ".join(reasons)


def costs(s: Scenario, c: CostModel) -> dict[str, float]:
    rag_daily = (
        s.queries_per_day * c.retrieval_context_tokens_per_query / 1e6 * c.context_cost_per_million_tokens
        + s.corpus_tokens / 1e6 * c.reindex_cost_per_million_tokens  # one full re-index/day (worst case)
    )
    longctx_daily = (
        s.queries_per_day * c.long_context_tokens_per_query / 1e6 * c.context_cost_per_million_tokens
    )
    return {
        "rag_estimate_daily_usd": round(rag_daily, 2),
        "long_context_estimate_daily_usd": round(longctx_daily, 2),
        "finetune_one_off_usd": c.finetune_cost_per_run,
    }


def main() -> None:
    model = CostModel()
    scenarios = [
        Scenario("Support chatbot", "daily", True, False, 2_000_000, 5_000),
        Scenario("Brand-voice assistant", "rarely", False, True, 50_000, 1_000),
        Scenario("Internal docs Q&A (small wiki)", "weekly", True, False, 150_000, 20_000),
    ]
    print("=" * 78)
    print("MODULE 01 — RAG vs fine-tuning vs long-context: decision walkthrough")
    print("=" * 78)
    print(
        "Assumptions: embedding $0.10/M tok, inference input $0.15/M tok, "
        "retrieval context 2k tok/query, long-context 100k tok/query, finetune $50/run.\n"
    )
    for s in scenarios:
        print(f"Scenario: {s.name}")
        print(f"  knowledge changes: {s.knowledge_change_freq} | citations: {s.need_citations}")
        print(f"  corpus: {s.corpus_tokens:,} tokens | volume: {s.queries_per_day:,} queries/day")
        est = costs(s, model)
        for k, v in est.items():
            print(f"  {k}: {v}")
        print(f"  recommendation: {recommend(s, model)}\n")
    print("Note: estimates use the printed assumptions — replace with your real prices.")
    print("The point is the *ratio*: RAG scales with evidence size, long-context with corpus size.")


if __name__ == "__main__":
    main()
