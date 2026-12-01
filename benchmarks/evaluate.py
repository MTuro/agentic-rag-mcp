"""Measure the vector-only baseline without loading a language model."""

import argparse
from collections.abc import Callable, Sequence
from time import perf_counter

from benchmarks.dataset import Dataset, Query
from benchmarks.experiment import common_arguments, experiment_index, write_csv, write_json
from benchmarks.metrics import RANKING_METRICS, column_means, latency_summary, ranking_metrics, validate_k
from rag.retriever import retrieve_vector_chunks
from rag.vector_store import SearchResult


def query_row(query: Query, results: Sequence[SearchResult], k: int) -> dict:
    ranking = [result.chunk_id for result in results]
    return {
        "id": query.id, "query": query.query, "category": query.category, "notes": query.notes,
        "answerable": any(query.relevance.values()), "relevance": query.relevance,
        "ranking": ranking, "retrieved_count": len(ranking),
        **ranking_metrics(ranking, query.relevance, k),
    }


def quality_summary(rows: list[dict], columns: Sequence[str] = RANKING_METRICS) -> dict:
    unanswerable = [row for row in rows if not row["answerable"]]
    return {
        "query_count": len(rows),
        "answerable_count": len(rows) - len(unanswerable),
        **column_means(rows, columns),
        "unanswerable_count": len(unanswerable),
        "unanswerable_returned_results": sum(row["retrieved_count"] > 0 for row in unanswerable),
    }


def evaluate(
    dataset: Dataset, retrieve: Callable[[str, int], Sequence[SearchResult]], *, k: int
) -> dict:
    validate_k(k)
    rows = []
    for query in dataset.queries:
        start = perf_counter()
        results = retrieve(query.query, k)
        elapsed = (perf_counter() - start) * 1000
        rows.append({**query_row(query, results, k), "retrieval_ms": elapsed})
    return {
        "top_k": k, **quality_summary(rows),
        "retrieval_ms": latency_summary([row["retrieval_ms"] for row in rows]), "queries": rows,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)
    validate_k(args.top_k)
    with experiment_index(args) as index:
        def retrieve(query: str, k: int) -> list[SearchResult]:
            return retrieve_vector_chunks(query, index.collection, model=index.model, top_k=k)

        warmup_started = perf_counter()
        retrieve(index.dataset.queries[0].query, args.top_k)
        first_query_ms = (perf_counter() - warmup_started) * 1000
        report = {
            "provenance": index.provenance, "first_query_ms": first_query_ms,
            "retrieval": "vector-only", **evaluate(index.dataset, retrieve, k=args.top_k),
        }
    write_json(args.output / "baseline.json", report)
    write_csv(args.output / "baseline.csv", report["queries"])
    print(f"Wrote {args.output / 'baseline.json'} and baseline.csv")


if __name__ == "__main__":
    main()
