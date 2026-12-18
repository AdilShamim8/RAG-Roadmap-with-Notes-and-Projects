"""Lexical search primitives: inverted index, TF-IDF and BM25.

Implemented from first principles (no external search library) so learners can
read every line, then verified against hand-computed values in tests.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from .text import tokenize

# BM25 defaults from Robertson & Zaragoza's "The Probabilistic Relevance Framework: BM25 and Beyond"
K1 = 1.5
B = 0.75


@dataclass
class Posting:
    """One term's occurrence record for one document: doc id -> term frequency."""

    doc_id: str
    term_frequency: int


class InvertedIndex:
    """A miniature inverted index: term dictionary + posting lists.

    This is the core data structure behind every lexical search engine
    (Lucene/Elasticsearch/OpenSearch included). Terms map to the documents
    that contain them, so search never scans the whole corpus.
    """

    def __init__(self) -> None:
        self._postings: dict[str, dict[str, int]] = {}  # term -> {doc_id: tf}
        self._doc_lengths: dict[str, int] = {}  # doc_id -> token count
        self._docs: dict[str, str] = {}  # doc_id -> raw text

    # -- construction -----------------------------------------------------
    def add(self, doc_id: str, text: str) -> None:
        """Index one document (idempotent per doc_id: re-adding replaces)."""
        if doc_id in self._docs:
            self.remove(doc_id)
        tokens = tokenize(text)
        self._docs[doc_id] = text
        self._doc_lengths[doc_id] = len(tokens)
        for term, tf in Counter(tokens).items():
            self._postings.setdefault(term, {})[doc_id] = tf

    def remove(self, doc_id: str) -> None:
        """Deletion via tombstone-free rebuild of affected posting lists."""
        if doc_id not in self._docs:
            return
        for term in [t for t, docs in self._postings.items() if doc_id in docs]:
            del self._postings[term][doc_id]
            if not self._postings[term]:  # drop empty posting lists
                del self._postings[term]
        del self._docs[doc_id]
        del self._doc_lengths[doc_id]

    # -- statistics -------------------------------------------------------
    @property
    def doc_count(self) -> int:
        return len(self._docs)

    def document_frequency(self, term: str) -> int:
        """Number of documents containing the term (for IDF)."""
        return len(self._postings.get(term.lower(), {}))

    def idf(self, term: str) -> float:
        """Inverse document frequency (BM25 flavor: smooth, always positive)."""
        n = self.doc_count
        df = self.document_frequency(term)
        if n == 0:
            return 0.0
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def avg_doc_length(self) -> float:
        return (sum(self._doc_lengths.values()) / len(self._doc_lengths)) if self._doc_lengths else 0.0

    # -- search -----------------------------------------------------------
    def postings_for(self, term: str) -> list[Posting]:
        return [
            Posting(doc_id, tf) for doc_id, tf in self._postings.get(term.lower(), {}).items()
        ]

    def search(self, query: str) -> list[tuple[str, int]]:
        """Pure intersection-free keyword search: docs containing ANY query term,
        ranked by number of matched terms then term frequency."""
        terms = tokenize(query)
        if not terms:
            return []
        scores: Counter[str] = Counter()
        for term in set(terms):
            for p in self.postings_for(term):
                scores[p.doc_id] += p.term_frequency
        return scores.most_common()


@dataclass
class BM25:
    """Okapi BM25 ranking over an InvertedIndex.

    score(q, d) = sum over query terms of
        IDF(term) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
    """

    index: InvertedIndex = field(default_factory=InvertedIndex)
    k1: float = K1
    b: float = B

    def score(self, query: str, doc_id: str) -> float:
        avgdl = self.index.avg_doc_length() or 1.0
        dl = self.index._doc_lengths.get(doc_id, 0)
        s = 0.0
        for term in set(tokenize(query)):
            tf = self.index._postings.get(term, {}).get(doc_id, 0)
            if tf == 0:
                continue
            idf = self.index.idf(term)
            s += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / avgdl))
        return s

    def search(self, query: str, top_k: int = 10, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        """Rank documents; ``allowed_ids`` enables request-scoped authorization.

        The authorization filter is applied BEFORE ranking so no unauthorized
        doc can ever appear, even at low scores (see security tests).
        """
        terms = tokenize(query)
        if not terms:
            return []
        candidates: set[str] = set()
        for term in set(terms):
            candidates.update(p.doc_id for p in self.index.postings_for(term))
        if allowed_ids is not None:
            candidates &= allowed_ids
        scored = [(d, self.score(query, d)) for d in candidates]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]


@dataclass
class TFIDF:
    """Classic TF-IDF vector scoring (cosine-free, weighted term overlap)."""

    index: InvertedIndex = field(default_factory=InvertedIndex)

    def score(self, query: str, doc_id: str) -> float:
        s = 0.0
        for term in set(tokenize(query)):
            tf = self.index._postings.get(term, {}).get(doc_id, 0)
            if tf:
                s += (1 + math.log(tf)) * self.index.idf(term)
        return s

    def search(self, query: str, top_k: int = 10, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        terms = tokenize(query)
        if not terms:
            return []
        candidates: set[str] = set()
        for term in set(terms):
            candidates.update(p.doc_id for p in self.index.postings_for(term))
        if allowed_ids is not None:
            candidates &= allowed_ids
        scored = [(d, self.score(query, d)) for d in candidates]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]
