"""Generation layer: context construction, grounded answering, abstention.

The default provider is deliberately *extractive and deterministic* — it builds
answers from retrieved evidence without any language model. This makes the
curriculum's first project runnable with zero API keys while still teaching the
real RAG contract: answer or abstain, always with citations. LLM providers plug
in behind the same interface.
"""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod

from .schemas import (
    AnswerStatus,
    Citation,
    GenerationResult,
    RetrievedChunk,
    monotonic_ms,
)
from .text import STOPWORDS, basic_token_count, tokenize


class ContextBuilder:
    """Assemble retrieved chunks into a prompt-ready context under a token budget.

    Order matters: evidence early and late in the context is used better than
    the middle ("lost in the middle"), so the strongest evidence goes first,
    and the budget is spent greedily by rank.
    """

    def __init__(self, max_tokens: int = 2000) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens

    def build(self, results: list[RetrievedChunk]) -> tuple[str, list[RetrievedChunk]]:
        """Return (context_text, included_results). Budget-safe, rank-ordered."""
        parts: list[str] = []
        included: list[RetrievedChunk] = []
        used = 0
        for rc in results:  # already rank-ordered by the retriever
            cost = basic_token_count(rc.chunk.content) + 2  # +2 for delimiters
            if used + cost > self.max_tokens and parts:
                break
            parts.append(f"[{rc.chunk.id}] {rc.chunk.content}")
            included.append(rc)
            used += cost
        return "\n\n".join(parts), included


class GenerationProvider(ABC):
    """Answer generation interface. Default impls need no API key."""

    @abstractmethod
    def generate(self, query: str, context: str, evidence: list[RetrievedChunk]) -> GenerationResult:
        """Produce a GenerationResult from evidence. Must never fabricate citations."""


class ExtractiveProvider(GenerationProvider):
    """Deterministic extractive answers — honestly labeled, no LLM involved.

    Strategy: score each evidence chunk for *content-word* overlap (stop-words
    excluded, so "is/the/of" cannot fake relevance); if the best score is below
    ``min_relevance``, abstain. Otherwise return the best-matching sentence(s)
    verbatim with citations. An LLM provider replaces this class; the
    abstention/citation contract stays identical.
    """

    def __init__(self, min_relevance: float = 0.15, max_sentences: int = 2) -> None:
        self.min_relevance = min_relevance
        self.max_sentences = max_sentences

    @staticmethod
    def _content_terms(text: str) -> set[str]:
        return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1}

    @staticmethod
    def _sentences(text: str) -> list[str]:
        import re

        return [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]

    def generate(self, query: str, context: str, evidence: list[RetrievedChunk]) -> GenerationResult:
        start = time.perf_counter()
        result = GenerationResult(
            request_id=uuid.uuid4().hex[:12],
            status=AnswerStatus.ABSTAINED,
            latency_ms=0.0,
        )
        result.retrieved = evidence
        if not evidence:
            return result

        q_terms = self._content_terms(query)
        best_rc: RetrievedChunk | None = None
        best_score = 0.0
        for rc in evidence:
            overlap = len(q_terms & self._content_terms(rc.chunk.content))
            score = overlap / max(len(q_terms), 1)
            if score > best_score:
                best_score, best_rc = score, rc

        if best_rc is None or best_score < self.min_relevance:
            result.latency_ms = monotonic_ms(start)
            return result  # abstain: no sufficiently relevant evidence

        # extract the sentences with the highest query overlap
        scored_sentences = []
        for rc in evidence:
            for sent in self._sentences(rc.chunk.content):
                ov = len(q_terms & self._content_terms(sent))
                if ov:
                    scored_sentences.append((ov, sent, rc))
        scored_sentences.sort(key=lambda x: -x[0])
        top = scored_sentences[: self.max_sentences]

        answer_parts: list[str] = []
        for _, sent, rc in top:
            answer_parts.append(sent)
            result.citations.append(
                Citation(
                    document_id=rc.chunk.document_id,
                    chunk_id=rc.chunk.id,
                    source=rc.chunk.metadata.source,
                    title=rc.chunk.metadata.title,
                    page=rc.chunk.metadata.page,
                    quote=sent,
                )
            )
        result.answer = " ".join(answer_parts)
        result.status = AnswerStatus.ANSWERED
        result.latency_ms = monotonic_ms(start)
        return result


class RagPipeline:
    """The end-to-end RAG request handler: retrieve -> build context -> generate.

    Retrieval is injected, so any strategy (dense, hybrid, reranked) works; the
    pipeline only guarantees the contract: every answered request carries
    citations, and missing evidence leads to abstention, not invention.
    """

    def __init__(
        self,
        retriever,
        provider: GenerationProvider | None = None,
        context_builder: ContextBuilder | None = None,
        top_k: int = 5,
    ) -> None:
        self.retriever = retriever
        self.provider = provider or ExtractiveProvider()
        self.context_builder = context_builder or ContextBuilder()
        self.top_k = top_k

    def run(self, query: str, allowed_ids: set[str] | None = None) -> GenerationResult:
        results = self.retriever.retrieve(query, top_k=self.top_k, allowed_ids=allowed_ids)
        context, included = self.context_builder.build(results)
        return self.provider.generate(query, context, included)
