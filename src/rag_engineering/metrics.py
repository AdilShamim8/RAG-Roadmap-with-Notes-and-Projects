"""Retrieval and generation evaluation metrics — implemented from scratch.

Every metric has a hand-computable example in the tests (``tests/test_metrics.py``),
so learners can verify the math by hand before trusting the number. This is the
module the benchmarks and the evaluation runner build on (Module 09).
"""

from __future__ import annotations

import math
from collections import Counter

from .schemas import Citation


# ---------------------------------------------------------------- retrieval
def precision_at_k(retrieved: list[str], relevant: set[str], k: int | None = None) -> float:
    """P@k = |relevant ∩ retrieved[:k]| / k. Zero when nothing was retrieved."""
    if k is not None:
        retrieved = retrieved[:k]
    if not retrieved:
        return 0.0
    return len(set(retrieved) & relevant) / len(retrieved)


def recall_at_k(retrieved: list[str], relevant: set[str], k: int | None = None) -> float:
    """R@k = |relevant ∩ retrieved[:k]| / |relevant|. Zero for empty gold sets."""
    if k is not None:
        retrieved = retrieved[:k]
    if not relevant:
        return 0.0
    return len(set(retrieved) & relevant) / len(relevant)


def hit_rate(retrieved: list[str], relevant: set[str], k: int | None = None) -> float:
    """1.0 if any relevant doc appears in the top-k, else 0.0 (binary recall)."""
    if k is not None:
        retrieved = retrieved[:k]
    return 1.0 if set(retrieved) & relevant else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """RR = 1 / rank of the first relevant result (0 if none)."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(runs: list[list[str]], relevant_sets: list[set[str]]) -> float:
    """MRR = mean of reciprocal ranks over queries."""
    if len(runs) != len(relevant_sets) or not runs:
        raise ValueError("runs and relevant_sets must be non-empty and aligned")
    return sum(reciprocal_rank(r, g) for r, g in zip(runs, relevant_sets)) / len(runs)


def average_precision(retrieved: list[str], relevant: set[str]) -> float:
    """AP = mean over relevant positions of precision@that-position.

    AP only rewards *ranking quality among relevant docs*, and divides by
    |relevant| — so missing relevant docs lower the score even at high ranks.
    """
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def mean_average_precision(runs: list[list[str]], relevant_sets: list[set[str]]) -> float:
    if len(runs) != len(relevant_sets) or not runs:
        raise ValueError("runs and relevant_sets must be non-empty and aligned")
    return sum(average_precision(r, g) for r, g in zip(runs, relevant_sets)) / len(runs)


def ndcg_at_k(
    retrieved: list[str],
    relevance: dict[str, float],
    k: int | None = None,
) -> float:
    """Normalized Discounted Cumulative Gain.

    DCG@k  = sum over positions i of (2^rel_i - 1) / log2(i + 1)
    nDCG@k = DCG@k / IDCG@k, where IDCG is the DCG of the ideal ranking.
    Graded relevance (0, 1, 2, ...) is supported; 1.0 is a perfect ranking.
    """
    if k is not None:
        retrieved = retrieved[:k]
    dcg = sum(
        (2 ** relevance.get(d, 0.0) - 1) / math.log2(i + 1)
        for i, d in enumerate(retrieved, start=1)
    )
    ideal = sorted(relevance.values(), reverse=True)[: len(retrieved) or None]
    idcg = sum((2 ** r - 1) / math.log2(i + 1) for i, r in enumerate(ideal, start=1) if r > 0)
    return dcg / idcg if idcg > 0 else 0.0


# --------------------------------------------------------------- generation
def answer_correctness_simple(predicted: str, expected: str) -> float:
    """Token-overlap correctness (F1 over bag of words).

    A cheap reference-based proxy, not a semantic judge — label it as such.
    Real correctness grading is human or LLM-as-judge (with its own caveats).
    """
    from .text import tokenize

    p, e = Counter(tokenize(predicted)), Counter(tokenize(expected))
    overlap = sum((p & e).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(p.values())
    recall = overlap / sum(e.values())
    return 2 * precision * recall / (precision + recall)


def faithfulness_token_check(answer: str, evidence: list[str]) -> float:
    """Fraction of answer tokens supported by the evidence (strict bag-of-words).

    This is a *lower bound* on faithfulness: paraphrases score low even when
    faithful, so use it for deterministic regression tests, not real grading.
    """
    from .text import tokenize

    if not answer.strip():
        return 0.0
    evidence_tokens = set()
    for e in evidence:
        evidence_tokens.update(tokenize(e))
    answer_tokens = tokenize(answer)
    if not answer_tokens:
        return 0.0
    supported = sum(1 for t in answer_tokens if t in evidence_tokens)
    return supported / len(answer_tokens)


def citation_validity(citations: list[Citation], evidence_ids: set[str]) -> float:
    """Fraction of citations that reference chunks actually in the evidence set."""
    if not citations:
        return 0.0
    valid = sum(1 for c in citations if c.chunk_id in evidence_ids)
    return valid / len(citations)


def citation_coverage(citations: list[Citation], evidence_ids: set[str]) -> float:
    """Fraction of evidence chunks that the answer actually cites."""
    if not evidence_ids:
        return 0.0
    cited = {c.chunk_id for c in citations}
    return len(cited & evidence_ids) / len(evidence_ids)


def abstention_correctness(
    answered: bool, answerable: bool
) -> float:
    """Score abstention behavior: correct behavior earns 1.0.

    - abstain on unanswerable  -> 1.0 (correct caution)
    - answer when answerable   -> 1.0 (correct confidence)
    - answer the unanswerable  -> 0.0 (hallucination risk)
    - abstain when answerable  -> 0.0 (missed opportunity)
    """
    return 1.0 if answered == answerable else 0.0
