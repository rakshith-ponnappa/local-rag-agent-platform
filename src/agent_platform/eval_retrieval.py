"""Evaluate retrieval quality against a labeled eval set.

Loads a vector index and a JSON eval file, runs the retriever for every query,
and reports averaged Hit@k, Precision@k, Recall@k, MRR and nDCG@k. Use it to
compare search modes, embedders, chunk sizes, or top_k settings over time.

    python -m agent_platform.eval_retrieval \
        --index-file ./artifacts/index.json \
        --eval-file ./evals/retrieval_eval.json \
        --k 3 --mode hybrid
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from agent_platform.embeddings import Embedder, HashingEmbedder, OllamaEmbedder
from agent_platform.eval_metrics import (
    hit_at_k,
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from agent_platform.hybrid_search import SEARCH_MODES, Retriever, SearchMode
from agent_platform.vector_store import LocalVectorStore


@dataclass
class EvalReport:
    num_cases: int
    k: int
    hit_at_k: float
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float


def load_eval_cases(eval_file: Path) -> list[dict]:
    data = json.loads(eval_file.read_text(encoding="utf-8"))
    cases = data.get("cases", [])
    if not cases:
        raise ValueError("eval file has no cases")
    return cases


def evaluate(
    store: LocalVectorStore,
    embedder: Embedder,
    cases: list[dict],
    k: int,
    mode: SearchMode = "vector",
) -> EvalReport:
    hits: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    rr: list[float] = []
    ndcgs: list[float] = []
    retriever = Retriever(store, embedder)

    for case in cases:
        query = case["query"]
        relevant = case["relevant_chunk_ids"]
        results = retriever.search(query, top_k=k, mode=mode)
        retrieved_ids = [result.chunk_id for result in results]

        hits.append(hit_at_k(retrieved_ids, relevant, k))
        precisions.append(precision_at_k(retrieved_ids, relevant, k))
        recalls.append(recall_at_k(retrieved_ids, relevant, k))
        rr.append(reciprocal_rank(retrieved_ids, relevant))
        ndcgs.append(ndcg_at_k(retrieved_ids, relevant, k))

    return EvalReport(
        num_cases=len(cases),
        k=k,
        hit_at_k=mean(hits),
        precision_at_k=mean(precisions),
        recall_at_k=mean(recalls),
        mrr=mean(rr),
        ndcg_at_k=mean(ndcgs),
    )


def make_embedder(name: str) -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name == "ollama":
        return OllamaEmbedder()
    raise ValueError(f"unknown embedder: {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--index-file", required=True, help="Vector index JSON")
    parser.add_argument("--eval-file", required=True, help="Labeled eval JSON")
    parser.add_argument("--k", type=int, default=3, help="Top-k cutoff for metrics")
    parser.add_argument("--embedder", choices=["hashing", "ollama"], default="hashing")
    parser.add_argument("--mode", choices=SEARCH_MODES, default="vector", help="Search mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    store = LocalVectorStore.load(Path(args.index_file).expanduser().resolve())
    cases = load_eval_cases(Path(args.eval_file).expanduser().resolve())
    embedder = make_embedder(args.embedder)

    report = evaluate(store, embedder, cases, k=args.k, mode=args.mode)

    print("Retrieval evaluation")
    print(f"  mode         : {args.mode}")
    print(f"  cases        : {report.num_cases}")
    print(f"  k            : {report.k}")
    print(f"  Hit@{report.k}       : {report.hit_at_k:.3f}")
    print(f"  Precision@{report.k} : {report.precision_at_k:.3f}")
    print(f"  Recall@{report.k}    : {report.recall_at_k:.3f}")
    print(f"  MRR          : {report.mrr:.3f}")
    print(f"  nDCG@{report.k}       : {report.ndcg_at_k:.3f}")


if __name__ == "__main__":
    main()
