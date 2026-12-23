"""Keyword (BM25) and hybrid retrieval over the local vector store.

Embeddings are good at paraphrase, while keyword search is good at exact terms
such as command names, error codes and identifiers. Hybrid search runs both and
merges the two rankings with Reciprocal Rank Fusion (RRF):

    rrf(chunk) = sum over rankings of 1 / (rrf_k + rank)

RRF only looks at ranks, so BM25 scores and cosine similarities never have to
be put on a common scale. Everything here is pure Python and deterministic.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from typing import Literal, get_args

from agent_platform.embeddings import Embedder, tokenize
from agent_platform.vector_store import LocalVectorStore, SearchResult, VectorRecord

SearchMode = Literal["vector", "keyword", "hybrid"]
SEARCH_MODES: tuple[str, ...] = get_args(SearchMode)

RRF_K = 60


class BM25Index:
    """Okapi BM25 over the text of each record."""

    def __init__(self, records: list[VectorRecord], k1: float = 1.5, b: float = 0.75) -> None:
        self._records = list(records)
        self._k1 = k1
        self._b = b
        self._term_counts = [Counter(tokenize(record.text)) for record in self._records]
        self._lengths = [sum(counts.values()) for counts in self._term_counts]
        self._avg_length = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        self._doc_freq = Counter(term for counts in self._term_counts for term in counts)

    def _idf(self, term: str) -> float:
        freq = self._doc_freq[term]
        return math.log(1.0 + (len(self._records) - freq + 0.5) / (freq + 0.5))

    def query(self, text: str, top_k: int = 3) -> list[SearchResult]:
        """Best ``top_k`` records. Records that share no term with the query are left out."""
        if top_k <= 0:
            raise ValueError("top_k must be > 0")
        terms = list(dict.fromkeys(tokenize(text)))
        results: list[SearchResult] = []
        for record, counts, length in zip(self._records, self._term_counts, self._lengths):
            score = 0.0
            for term in terms:
                count = counts[term]
                if count:
                    norm = self._k1 * (1.0 - self._b + self._b * length / self._avg_length)
                    score += self._idf(term) * count * (self._k1 + 1.0) / (count + norm)
            if score > 0.0:
                results.append(SearchResult(record.chunk_id, record.text, score, record.metadata))
        results.sort(key=lambda result: result.score, reverse=True)
        return results[:top_k]


def reciprocal_rank_fusion(
    rankings: list[list[SearchResult]], top_k: int, rrf_k: int = RRF_K
) -> list[SearchResult]:
    """Merge ranked lists. The returned ``score`` is the RRF score."""
    if top_k <= 0:
        raise ValueError("top_k must be > 0")
    scores: dict[str, float] = {}
    first_seen: dict[str, SearchResult] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            first_seen.setdefault(result.chunk_id, result)
    # sorted() is stable, so ties keep the order of the earlier ranking.
    ordered = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)
    return [replace(first_seen[chunk_id], score=scores[chunk_id]) for chunk_id in ordered[:top_k]]


class Retriever:
    """Runs a query against a store in ``vector``, ``keyword`` or ``hybrid`` mode."""

    def __init__(self, store: LocalVectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder
        self._bm25: BM25Index | None = None
        self._bm25_size = 0

    def _keyword(self, query: str, top_k: int) -> list[SearchResult]:
        # Records can only be added to a store, so its size tells if the index is stale.
        if self._bm25 is None or self._bm25_size != len(self.store):
            records = self.store.records
            self._bm25 = BM25Index(records)
            self._bm25_size = len(records)
        return self._bm25.query(query, top_k)

    def _vector(self, query: str, top_k: int) -> list[SearchResult]:
        return self.store.query(self.embedder.embed_one(query), top_k=top_k)

    def search(self, query: str, top_k: int = 3, mode: SearchMode = "vector") -> list[SearchResult]:
        if mode == "vector":
            return self._vector(query, top_k)
        if mode == "keyword":
            return self._keyword(query, top_k)
        if mode == "hybrid":
            # Fuse deeper lists than requested, so a chunk ranked just below
            # top_k in both rankings can still win.
            depth = max(top_k * 4, 20)
            # Chunks with no similarity have no meaningful rank, so they get no vote.
            similar = [result for result in self._vector(query, depth) if result.score > 0.0]
            return reciprocal_rank_fusion([similar, self._keyword(query, depth)], top_k)
        raise ValueError(f"unknown search mode: {mode}")
