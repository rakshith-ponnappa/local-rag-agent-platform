import pytest

from agent_platform.embeddings import HashingEmbedder
from agent_platform.hybrid_search import (
    BM25Index,
    Retriever,
    reciprocal_rank_fusion,
)
from agent_platform.vector_store import LocalVectorStore, SearchResult, VectorRecord

TEXTS = {
    "pods": "a pod is the smallest deployable unit and pods are scheduled on nodes",
    "errors": "the kubelet reports ImagePullBackOff when an image cannot be pulled",
    "slo": "an error budget is the unreliability an slo allows",
}


def _store(embedder: HashingEmbedder) -> LocalVectorStore:
    store = LocalVectorStore()
    store.add([VectorRecord(cid, text, embedder.embed_one(text)) for cid, text in TEXTS.items()])
    return store


def _ranking(*chunk_ids: str) -> list[SearchResult]:
    return [SearchResult(cid, cid, 0.0, {}) for cid in chunk_ids]


def test_bm25_ranks_exact_term_first_and_drops_non_matches() -> None:
    index = BM25Index(_store(HashingEmbedder()).records)
    results = index.query("imagepullbackoff", top_k=3)
    assert [result.chunk_id for result in results] == ["errors"]
    assert index.query("zebra", top_k=3) == []


def test_bm25_weights_rare_terms_above_common_ones() -> None:
    records = [
        VectorRecord("common", "node node node", []),
        VectorRecord("rare", "node taint here", []),
        VectorRecord("other", "node drain here", []),
    ]
    assert BM25Index(records).query("node taint", top_k=1)[0].chunk_id == "rare"


def test_bm25_handles_an_empty_index() -> None:
    assert BM25Index([]).query("anything") == []


def test_rrf_scores_and_order() -> None:
    fused = reciprocal_rank_fusion([_ranking("a", "b"), _ranking("b", "c")], top_k=3, rrf_k=60)
    assert [result.chunk_id for result in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_retriever_modes_find_the_right_chunk(mode) -> None:
    embedder = HashingEmbedder()
    retriever = Retriever(_store(embedder), embedder)
    results = retriever.search("what is an error budget", top_k=1, mode=mode)
    assert [result.chunk_id for result in results] == ["slo"]


def test_retriever_rejects_bad_arguments() -> None:
    embedder = HashingEmbedder()
    retriever = Retriever(_store(embedder), embedder)
    with pytest.raises(ValueError):
        retriever.search("x", mode="nope")  # type: ignore[arg-type]
    for mode in ("vector", "keyword", "hybrid"):
        with pytest.raises(ValueError):
            retriever.search("x", top_k=0, mode=mode)


def test_hybrid_ignores_chunks_without_any_similarity() -> None:
    class UnrelatedEmbedder(HashingEmbedder):
        def embed_one(self, text: str) -> list[float]:
            return [0.0] * self.dim

    retriever = Retriever(_store(HashingEmbedder()), UnrelatedEmbedder())
    assert [r.chunk_id for r in retriever.search("imagepullbackoff", mode="hybrid")] == ["errors"]


def test_keyword_index_follows_records_added_later() -> None:
    embedder = HashingEmbedder()
    store = _store(embedder)
    retriever = Retriever(store, embedder)
    assert retriever.search("taint", mode="keyword") == []
    store.add([VectorRecord("taints", "a taint repels pods", embedder.embed_one("a taint"))])
    assert [r.chunk_id for r in retriever.search("taint", mode="keyword")] == ["taints"]
