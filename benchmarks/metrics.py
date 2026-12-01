"""Chunk-level ranking metrics and descriptive latency statistics."""

from collections.abc import Mapping, Sequence
from math import log2
from statistics import mean, median, quantiles


RANKING_METRICS = ("precision_at_k", "recall_at_k", "mrr", "mrr_at_k", "ndcg_at_k", "hit_rate_at_k")


def validate_k(k: int) -> None:
    if type(k) is not int or k <= 0:
        raise ValueError("K must be a positive integer.")


def ranking_metrics(
    ranking: Sequence[str], relevance: Mapping[str, int], k: int
) -> dict[str, float | None]:
    """Deduplicate before cutting at K; positive grades count as relevant."""
    validate_k(k)
    relevant = {item: grade for item, grade in relevance.items() if grade > 0}
    if not relevant:
        return dict.fromkeys(RANKING_METRICS)

    unique = list(dict.fromkeys(ranking))
    top = unique[:k]
    hits = len(relevant.keys() & set(top))
    first = next((rank for rank, item in enumerate(unique, 1) if item in relevant), None)
    dcg = _discounted_gain([relevant.get(item, 0) for item in top])
    ideal = _discounted_gain(sorted(relevant.values(), reverse=True)[:k])
    return {
        "precision_at_k": hits / k,
        "recall_at_k": hits / len(relevant),
        "mrr": 1 / first if first else 0.0,
        "mrr_at_k": 1 / first if first and first <= k else 0.0,
        "ndcg_at_k": dcg / ideal,
        "hit_rate_at_k": float(hits > 0),
    }


def _discounted_gain(grades: Sequence[int]) -> float:
    return sum((2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1))


def column_means(
    rows: Sequence[Mapping[str, float | None]], columns: Sequence[str]
) -> dict[str, float | None]:
    averages = {}
    for column in columns:
        values = [row[column] for row in rows if row[column] is not None]
        averages[column] = mean(values) if values else None
    return averages


def latency_summary(samples: Sequence[float]) -> dict[str, float | None]:
    """Return mean, median and inclusive linearly interpolated P95."""
    if not samples:
        return dict.fromkeys(("mean", "p50", "p95"))
    return {
        "mean": mean(samples),
        "p50": median(samples),
        "p95": quantiles(samples, n=20, method="inclusive")[-1] if len(samples) > 1 else samples[0],
    }
