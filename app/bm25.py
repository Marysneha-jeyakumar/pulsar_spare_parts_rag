"""A small, genuine Okapi BM25 index (no external dependency).

Which BM25 this project uses
  PostgreSQL's ts_rank / full-text search is NOT BM25, and no BM25 extension ships with the
  pgvector/pgvector:pg16 image. Changing the database image or installing an extension would be a
  deployment change for a 731-row catalogue, so BM25 here is a lightweight in-process index that is
  built at start-up FROM THE VERIFIED POSTGRESQL RECORDS (descriptions and assembly names). PostgreSQL
  stays the only source of catalogue facts; this index only orders candidates.

Scoring: Okapi BM25 with k1 = 1.5, b = 0.75 and idf = ln(1 + (N - df + 0.5) / (df + 0.5)).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Hashable, Iterable


class BM25Index:
    def __init__(self, documents: dict[Hashable, list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._tf: dict[Hashable, Counter[str]] = {d: Counter(tokens) for d, tokens in documents.items()}
        self._len: dict[Hashable, int] = {d: len(tokens) for d, tokens in documents.items()}
        self.n = len(documents)
        self.avgdl = (sum(self._len.values()) / self.n) if self.n else 0.0
        self._df: Counter[str] = Counter()
        for tf in self._tf.values():
            self._df.update(tf.keys())

    def idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def score(self, doc_id: Hashable, terms: Iterable[str]) -> float:
        tf = self._tf.get(doc_id)
        if not tf:
            return 0.0
        length = self._len[doc_id]
        total = 0.0
        for term in set(terms):
            freq = tf.get(term, 0)
            if not freq:
                continue
            norm = freq + self.k1 * (1.0 - self.b + self.b * length / (self.avgdl or 1.0))
            total += self.idf(term) * freq * (self.k1 + 1.0) / norm
        return total

    def scores(self, terms: Iterable[str], doc_ids: Iterable[Hashable] | None = None) -> dict[Hashable, float]:
        ids = list(doc_ids) if doc_ids is not None else list(self._tf)
        terms = list(terms)
        return {d: self.score(d, terms) for d in ids}


def rrf(rankings: list[list[Hashable]], k: int = 60) -> dict[Hashable, float]:
    """Reciprocal Rank Fusion: sum of 1 / (k + rank) over several ranked lists (rank starts at 1).

    It only orders candidates that something else has already made eligible; it never creates
    evidence and never decides confidence."""
    fused: dict[Hashable, float] = {}
    for ranking in rankings:
        for position, doc_id in enumerate(ranking, 1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + position)
    return fused
