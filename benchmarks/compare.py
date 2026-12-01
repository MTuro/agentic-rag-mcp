"""Compare paired vector and Cross-Encoder rankings on the same corpora."""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
import logging
from pathlib import Path
from time import perf_counter

from benchmarks.dataset import Dataset, Query
from benchmarks.evaluate import quality_summary, query_row
from benchmarks.experiment import common_arguments, experiment_index, write_csv, write_json
from benchmarks.metrics import RANKING_METRICS, latency_summary
from config import RerankerSettings
from rag.reranker import CrossEncoderReranker, NoOpReranker, RerankedResult, Reranker, RerankRun, run_reranker
from rag.retriever import retrieve_vector_chunks
from rag.vector_store import SearchResult


@dataclass(frozen=True)
class Experiment:
    id: str
    candidates: int
    final_k: int
    rerank: bool


EXPERIMENTS = (
    Experiment("E1", 5, 5, False),
    Experiment("E2", 10, 5, False),
    Experiment("E3", 10, 5, True),
    Experiment("E4", 20, 5, False),
    Experiment("E5", 20, 5, True),
    Experiment("E6", 50, 5, False),
    Experiment("E7", 50, 5, True),
    Experiment("E8", 20, 10, False),
    Experiment("E9", 20, 10, True),
)
QUALITY_COLUMNS = (*RANKING_METRICS, "candidate_recall")
LATENCY_COLUMNS = ("retrieval_ms", "reranking_ms", "total_ms")
COMPARISONS = (("E2", "E3"), ("E4", "E5"), ("E6", "E7"), ("E8", "E9"))
DELTA_TOLERANCE = 1e-12
Retrieve = Callable[[str, int], list[SearchResult]]


def _timed_retrieval(retrieve: Retrieve, query: str, top_n: int) -> tuple[list[SearchResult], float]:
    start = perf_counter()
    results = retrieve(query, top_n)
    return results, (perf_counter() - start) * 1000


def _observation(
    query: Query, experiment: Experiment, candidates: list[SearchResult],
    retrieval_ms: float, outcome: RerankRun,
) -> dict:
    candidate_ids = [item.chunk_id for item in candidates]
    ranked_ids = [item.chunk_id for item in outcome.results]
    if sorted(ranked_ids) != sorted(candidate_ids):
        raise ValueError("A re-ranker must return a permutation of the supplied candidate pool.")
    relevant = {chunk_id for chunk_id, grade in query.relevance.items() if grade > 0}
    hits = len(relevant.intersection(candidate_ids))
    final_results = outcome.results[:experiment.final_k]
    return {
        "experiment": experiment.id,
        **query_row(query, outcome.results, experiment.final_k),
        "candidate_ids": candidate_ids,
        "final_ranking": [item.chunk_id for item in final_results],
        "vector_distances": [item.distance for item in final_results],
        "rerank_scores": [item.rerank_score if isinstance(item, RerankedResult) else None
                          for item in final_results],
        "candidate_count": len(candidate_ids),
        "candidate_recall": hits / len(relevant) if relevant else None,
        "candidate_pool_miss": bool(relevant) and hits == 0,
        "retrieval_ms": retrieval_ms,
        "reranking_ms": outcome.duration_ms,
        "total_ms": retrieval_ms + outcome.duration_ms,
        "device": outcome.device,
        "failure": outcome.failure,
        "fallback": outcome.fallback,
    }


def _query_results(rows: list[dict]) -> dict:
    """Use the first pass for quality and all passes for warm latency and failures."""
    representative = dict(rows[0])
    representative["ranking_stable"] = all(
        row["candidate_ids"] == representative["candidate_ids"]
        and row["ranking"] == representative["ranking"]
        for row in rows
    )
    representative["samples"] = [
        {key: row[key] for key in (*LATENCY_COLUMNS, "device", "failure", "fallback")} for row in rows
    ]
    for field in LATENCY_COLUMNS:
        representative[field] = latency_summary([row[field] for row in rows])
    return representative


def _group_metrics(rows: list[dict]) -> dict:
    return {
        **quality_summary(rows, QUALITY_COLUMNS),
        "candidate_pool_misses": sum(row["candidate_pool_miss"] for row in rows),
    }


def aggregate(rows: list[dict]) -> dict:
    samples = [sample for row in rows for sample in row["samples"]]
    categories = sorted({row["category"] for row in rows})
    failures = sum(sample["failure"] is not None for sample in samples)
    fallbacks = sum(sample["fallback"] for sample in samples)
    return {
        **_group_metrics(rows),
        **{key: latency_summary([sample[key] for sample in samples]) for key in LATENCY_COLUMNS},
        "sample_count": len(samples),
        "reranking_failure_rate": failures / len(samples),
        "fallback_rate": fallbacks / len(samples),
        "unstable_queries": sum(not row["ranking_stable"] for row in rows),
        "by_category": {
            category: _group_metrics([row for row in rows if row["category"] == category])
            for category in categories
        },
    }


def _deltas(before: dict, after: dict, columns: Sequence[str]) -> dict:
    result = {}
    for label in columns:
        old, new = before[label], after[label]
        delta = new - old if old is not None and new is not None else None
        result[label] = {
            "absolute": delta,
            "relative_pct": delta / old * 100 if delta is not None and old else None,
        }
    return result


def paired_analysis(experiments: dict[str, dict]) -> list[dict]:
    comparisons = []
    for baseline_id, reranked_id in COMPARISONS:
        baseline, reranked = experiments[baseline_id], experiments[reranked_id]
        categories = baseline["summary"]["by_category"]
        by_query = []
        for left, right in zip(baseline["queries"], reranked["queries"], strict=True):
            if left["id"] != right["id"] or left["candidate_ids"] != right["candidate_ids"]:
                raise ValueError("Paired comparisons require the same queries and candidate IDs.")
            deltas = _deltas(left, right, QUALITY_COLUMNS)
            change = deltas["ndcg_at_k"]["absolute"]
            if change is None:
                classification = "unanswerable"
            elif left["candidate_pool_miss"]:
                classification = "candidate_pool_miss"
            elif abs(change) <= DELTA_TOLERANCE:
                classification = "unchanged"
            else:
                classification = "improved" if change > 0 else "regressed"
            by_query.append({
                "id": left["id"], "category": left["category"], "quality_deltas": deltas,
                "classification": classification,
                "added_mean_total_ms": right["total_ms"]["mean"] - left["total_ms"]["mean"],
            })
        comparisons.append({
            "baseline": baseline_id, "reranked": reranked_id,
            "quality_deltas": _deltas(baseline["summary"], reranked["summary"], QUALITY_COLUMNS),
            "added_total_ms": _deltas(baseline["summary"]["total_ms"], reranked["summary"]["total_ms"],
                                      ("mean", "p50", "p95")),
            "by_category": {
                category: _deltas(values, reranked["summary"]["by_category"][category], QUALITY_COLUMNS)
                for category, values in categories.items()
            },
            "queries": by_query,
        })
    return comparisons


def compare(
    dataset: Dataset, retrieve: Retrieve, reranker: Reranker,
    *, repeats: int = 5, fallback_enabled: bool = True,
) -> dict:
    """Run one shared retrieval per query, repetition and candidate count."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer.")
    if not dataset.queries:
        raise ValueError("The benchmark requires at least one query.")
    sizes = sorted({experiment.candidates for experiment in EXPERIMENTS})
    noop = NoOpReranker()
    warmup = dataset.queries[0].query
    warmup_samples = []
    for size in sizes:
        candidates, elapsed = _timed_retrieval(retrieve, warmup, size)
        warm = run_reranker(reranker, warmup, candidates, fallback_enabled=fallback_enabled) if size != 5 else None
        warmup_samples.append({
            "candidate_k": size, "retrieval_ms": elapsed,
            "reranking_ms": warm.duration_ms if warm else None,
            "device": warm.device if warm else None,
            "failure": warm.failure if warm else None,
            "fallback": warm.fallback if warm else False,
        })

    measurements: dict[tuple[str, str], list[dict]] = {}
    for repeat in range(repeats):
        query_offset = repeat % len(dataset.queries)
        size_offset = repeat % len(sizes)
        for query in dataset.queries[query_offset:] + dataset.queries[:query_offset]:
            for size in sizes[size_offset:] + sizes[:size_offset]:
                candidates, elapsed = _timed_retrieval(retrieve, query.query, size)
                experiments = [item for item in EXPERIMENTS if item.candidates == size]
                outcomes = {False: RerankRun(noop.rank(query.query, candidates), 0.0, noop.device)}
                if any(item.rerank for item in experiments):
                    outcomes[True] = run_reranker(
                        reranker, query.query, candidates, fallback_enabled=fallback_enabled,
                    )
                for item in experiments:
                    observation = _observation(query, item, candidates, elapsed, outcomes[item.rerank])
                    measurements.setdefault((item.id, query.id), []).append(observation)

    results = {}
    for item in EXPERIMENTS:
        rows = [_query_results(measurements[item.id, query.id]) for query in dataset.queries]
        results[item.id] = {"configuration": asdict(item), "summary": aggregate(rows), "queries": rows}
    return {
        "repeats": repeats, "warmup": warmup_samples, "experiments": results,
        "paired_comparisons": paired_analysis(results),
        "candidate_limit_example": _candidate_limit_example(dataset, retrieve, reranker, fallback_enabled),
    }


def _candidate_limit_example(
    dataset: Dataset, retrieve: Retrieve, reranker: Reranker, fallback_enabled: bool,
) -> dict | None:
    """Try a one-candidate pool outside the measured experiment matrix."""
    for query in dataset.queries:
        relevant = {chunk_id for chunk_id, grade in query.relevance.items() if grade > 0}
        if not relevant:
            continue
        candidates, retrieval_ms = _timed_retrieval(retrieve, query.query, 1)
        if not candidates or any(item.chunk_id in relevant for item in candidates):
            continue
        outcome = run_reranker(reranker, query.query, candidates, fallback_enabled=fallback_enabled)
        return _observation(query, Experiment("candidate-limit-example", 1, 1, True),
                            candidates, retrieval_ms, outcome)
    return None


def exports(report: dict, output: Path) -> None:
    summaries, queries = [], []
    by_experiment = {pair["reranked"]: pair for pair in report["paired_comparisons"]}
    for experiment_id, experiment in report["experiments"].items():
        summary = dict(experiment["summary"])
        for prefix in LATENCY_COLUMNS:
            summary.update({f"{prefix}_{key}": value for key, value in summary.pop(prefix).items()})
        pair = by_experiment.get(experiment_id)
        summaries.append({**experiment["configuration"], **summary,
                          "baseline_pair": pair["baseline"] if pair else None,
                          "paired_quality_deltas": pair["quality_deltas"] if pair else None,
                          "paired_total_latency_deltas": pair["added_total_ms"] if pair else None})
        paired_queries = {row["id"]: row for row in pair["queries"]} if pair else {}
        for row in experiment["queries"]:
            delta = paired_queries.get(row["id"], {})
            queries.append({**row, **delta})
    write_json(output / "comparison.json", report)
    write_csv(output / "comparison.csv", summaries)
    write_csv(output / "per_query_results.csv", queries)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--reranker-device")
    parser.add_argument("--reranker-revision")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    settings = RerankerSettings.from_env()
    settings = replace(settings, enabled=True, device=args.reranker_device or settings.device,
                       revision=args.reranker_revision or settings.revision)
    logging.basicConfig(level=logging.WARNING)

    from benchmarks.report import write_report
    import torch

    with experiment_index(args) as index:
        def retrieve(query: str, k: int) -> list[SearchResult]:
            return retrieve_vector_chunks(query, index.collection, model=index.model, top_k=k)

        reranker = CrossEncoderReranker(settings)
        start = perf_counter()
        reranker.initialize()
        initialization_ms = (perf_counter() - start) * 1000
        initial_device = reranker.device

        results = compare(index.dataset, retrieve, reranker,
                          repeats=args.repeats, fallback_enabled=settings.fallback_enabled)
        report = {
            "provenance": {
                **index.provenance,
                "software": {**index.provenance["software"], "matplotlib": version("matplotlib")},
                "reranker": {
                    "model": settings.model, "revision": reranker.revision,
                    "requested_device": settings.device, "initial_device": initial_device,
                    "final_device": reranker.device, "batch_size": settings.batch_size,
                    "gpu": torch.cuda.get_device_name(initial_device) if initial_device.startswith("cuda") else None,
                    "requested_max_length": settings.max_length, "max_length": reranker.max_length,
                    "fallback_enabled": settings.fallback_enabled,
                    "initialization_ms": initialization_ms,
                },
            },
            **results,
        }
    exports(report, args.output)
    write_report(report, args.output)
    print(f"Wrote comparative measurements, report and plots to {args.output}")


if __name__ == "__main__":
    main()
