"""Chunking strategies: turning documents into retrievable units.

Every strategy implements the same interface: ``chunk(text) -> list[str]``.
The choice of strategy is one of the highest-leverage decisions in a RAG
system — the chunking ablation benchmark in ``benchmarks/`` measures it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .text import basic_token_count

_SENTENCE_RE = re.compile(r"[^.!?।]+[.!?।]?", re.UNICODE)


def _split_sentences(text: str) -> list[str]:
    """Sentence split tolerant of Latin and Bengali danda (।) terminators."""
    sents = [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]
    return sents or ([text.strip()] if text.strip() else [])


@dataclass
class Chunker:
    """Base: character-based fixed-size window with optional overlap."""

    size: int = 512
    overlap: int = 64

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("chunk size must be positive")
        if self.overlap < 0 or self.overlap >= self.size:
            raise ValueError("overlap must satisfy 0 <= overlap < size")

    def chunk(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []
        step = self.size - self.overlap
        pieces: list[str] = []
        start = 0
        while start < len(text):
            piece = text[start : start + self.size].strip()
            if piece:
                pieces.append(piece)
            if start + self.size >= len(text):
                break
            start += step
        return pieces


@dataclass
class TokenChunker(Chunker):
    """Token-aware chunking: respect an approximate token budget per chunk.

    Uses chars/4 estimation so it stays dependency-free; swap in a real
    tokenizer for production budgets.
    """

    chars_per_token: float = 4.0

    def chunk(self, text: str) -> list[str]:
        target_chars = int(self.size * self.chars_per_token)
        return Chunker(size=target_chars, overlap=int(self.overlap * self.chars_per_token)).chunk(text)


@dataclass
class SentenceChunker(Chunker):
    """Group whole sentences until the size budget is exceeded."""

    def chunk(self, text: str) -> list[str]:
        sentences = _split_sentences(text)
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        for sent in sentences:
            if current and current_len + len(sent) + 1 > self.size:
                chunks.append(" ".join(current))
                # keep the last sentence(s) as overlap context
                current = [sent] if self.overlap else []
                current_len = len(sent)
            else:
                current.append(sent)
                current_len += len(sent) + 1
        if current:
            chunks.append(" ".join(current))
        return chunks


@dataclass
class RecursiveChunker(Chunker):
    """LangChain-style recursive splitting by separators, best-fit first.

    Tries paragraph breaks, then sentence boundaries, then words, so chunks
    break at the most natural boundary that still fits the budget.
    """

    separators: Sequence[str] = ("\n\n", "\n", ". ", " ")

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("chunk size must be positive")
        if self.overlap < 0 or self.overlap >= self.size:
            raise ValueError("overlap must satisfy 0 <= overlap < size")
        self.separators = list(self.separators)

    def chunk(self, text: str) -> list[str]:
        return self._recursive(text.strip())

    def _recursive(self, text: str) -> list[str]:
        if len(text) <= self.size:
            return [text] if text else []
        # choose the coarsest separator that actually splits the text
        for sep in self.separators:
            if sep in text:
                parts = [p.strip() for p in text.split(sep) if p.strip()]
                if len(parts) > 1:
                    return self._pack(parts)
        # no separator fits: hard character split
        return Chunker(size=self.size, overlap=self.overlap).chunk(text)

    def _pack(self, parts: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        for part in parts:
            if len(part) > self.size:  # recursively split oversized part
                if current:
                    chunks.append(" ".join(current))
                    current, current_len = [], 0
                chunks.extend(self._recursive(part))
                continue
            if current and current_len + len(part) + 1 > self.size:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            current.append(part)
            current_len += len(part) + 1
        if current:
            chunks.append(" ".join(current))
        return chunks


@dataclass
class SemanticChunker(Chunker):
    """Semantic chunking: cut where adjacent-sentence similarity drops.

    Similarity is embedding-agnostic here — cosine over simple character
    n-gram vectors (dependency-free). The *pattern* (threshold-based cutting)
    is what transfers to real embedding models.
    """

    threshold: float = 0.35
    ngram: int = 3

    def chunk(self, text: str) -> list[str]:
        sentences = _split_sentences(text)
        if len(sentences) <= 1:
            return [text.strip()] if text.strip() else []
        cutpoints = [0]
        for i in range(1, len(sentences)):
            sim = _ngram_cosine(sentences[i - 1], sentences[i], self.ngram)
            if sim < self.threshold:  # topic drift detected
                cutpoints.append(i)
        cutpoints.append(len(sentences))
        chunks = []
        for a, b in zip(cutpoints, cutpoints[1:]):
            piece = " ".join(sentences[a:b]).strip()
            # enforce a hard size cap by falling back to recursive packing
            if len(piece) > self.size * 2:
                piece_chunks = RecursiveChunker(size=self.size, overlap=self.overlap).chunk(piece)
                chunks.extend(piece_chunks)
            elif piece:
                chunks.append(piece)
        return chunks


def _ngram_vec(text: str, n: int) -> dict[str, int]:
    text = " ".join(text.lower().split())
    vec: dict[str, int] = {}
    for i in range(len(text) - n + 1):
        g = text[i : i + n]
        vec[g] = vec.get(g, 0) + 1
    return vec


def _ngram_cosine(a: str, b: str, n: int) -> float:
    va, vb = _ngram_vec(a, n), _ngram_vec(b, n)
    if not va or not vb:
        return 0.0
    dot = sum(va[g] * vb.get(g, 0) for g in va)
    na = sum(v * v for v in va.values()) ** 0.5
    nb = sum(v * v for v in vb.values()) ** 0.5
    return dot / (na * nb)


def chunk_document(text: str, strategy: str = "recursive", size: int = 512, overlap: int = 64) -> list[str]:
    """Factory used by the ingestion pipeline and benchmarks."""
    strategy = strategy.lower()
    if strategy == "fixed":
        return Chunker(size=size, overlap=overlap).chunk(text)
    if strategy == "token":
        return TokenChunker(size=size, overlap=overlap).chunk(text)
    if strategy == "sentence":
        return SentenceChunker(size=size, overlap=overlap).chunk(text)
    if strategy == "semantic":
        return SemanticChunker(size=size, overlap=overlap).chunk(text)
    if strategy == "recursive":
        return RecursiveChunker(size=size, overlap=overlap).chunk(text)
    raise ValueError(f"unknown chunking strategy: {strategy!r}")


def token_budget_of(chunks: list[str]) -> int:
    """Approximate total token footprint of a chunk list (context cost)."""
    return sum(basic_token_count(c) for c in chunks)
