"""Generate a Markdown report and headless plots from measured values."""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


_VECTOR = "#426c96"
_CROSS_ENCODER = "#c7532e"


def _colors(experiments: list[tuple[str, dict]]) -> list[str]:
    return [_CROSS_ENCODER if experiment["configuration"]["rerank"] else _VECTOR
            for _, experiment in experiments]


def _save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def _plot_metrics(experiments: list[tuple[str, dict]], path: Path) -> None:
    fields = {
        "recall": ("recall_at_k", "Recall@K"),
        "precision": ("precision_at_k", "Precision@K"),
        "mrr": ("mrr", "MRR across all candidates"),
        "ndcg": ("ndcg_at_k", "nDCG@K"),
    }
    labels = [f"{name}\nK={item['configuration']['final_k']}" for name, item in experiments]
    for name, (field, title) in fields.items():
        fig, ax = plt.subplots(figsize=(8, 3.6))
        values = [item["summary"][field] for _, item in experiments]
        ax.bar(labels, [float("nan") if value is None else value for value in values],
               color=_colors(experiments))
        ax.set(title=title, ylabel="Macro mean (answerable queries)", ylim=(0, 1.04))
        ax.legend(handles=[Patch(color=_VECTOR, label="Vector"),
                          Patch(color=_CROSS_ENCODER, label="Re-ranked")],
                  loc="lower right")
        if all(value is None for value in values):
            ax.text(0.5, 0.5, "No answerable queries", transform=ax.transAxes, ha="center")
        _save(fig, path / f"{name}.svg")


def _plot_performance(experiments: list[tuple[str, dict]], path: Path) -> None:
    labels = [name for name, _ in experiments]
    summaries = [data["summary"] for _, data in experiments]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = list(range(len(labels)))
    ax.bar([i - 0.18 for i in x], [s["total_ms"]["p50"] for s in summaries], 0.36,
           label="P50", color=_VECTOR)
    ax.bar([i + 0.18 for i in x], [s["total_ms"]["p95"] for s in summaries], 0.36,
           label="P95", color=_CROSS_ENCODER)
    ax.set(title="Warm pipeline latency", ylabel="Milliseconds", xticks=x, xticklabels=labels)
    ax.legend()
    _save(fig, path / "latency.svg")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    for enabled, color, label in ((False, _VECTOR, "Vector"), (True, _CROSS_ENCODER, "Re-ranked")):
        points = [(name, item["summary"]["total_ms"]["p50"], item["summary"]["ndcg_at_k"])
                  for name, item in experiments
                  if item["configuration"]["rerank"] == enabled
                  and item["summary"]["ndcg_at_k"] is not None]
        if points:
            ax.scatter([point[1] for point in points], [point[2] for point in points],
                       color=color, label=label)
            for index, (name, latency, ndcg) in enumerate(points):
                ax.annotate(name, (latency, ndcg), xytext=(5 + 12 * index, 4 + 7 * (index % 2)),
                            textcoords="offset points")
    ax.set(title="Retrieval quality versus warm latency", xlabel="Pipeline P50 (ms)", ylabel="nDCG@K")
    if ax.collections:
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No answerable queries", transform=ax.transAxes, ha="center")
    _save(fig, path / "quality_vs_latency.svg")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    for enabled, color, label in ((False, _VECTOR, "Vector"), (True, _CROSS_ENCODER, "Re-ranked")):
        points = [(data["configuration"]["candidates"], data["summary"]["recall_at_k"])
                  for _, data in experiments if data["configuration"]["final_k"] == 5
                  and data["configuration"]["rerank"] == enabled
                  and data["summary"]["recall_at_k"] is not None]
        if points:
            ax.plot([point[0] for point in points], [point[1] for point in points], marker="o",
                    color=color, label=label)
    ax.set(title="Recall by requested candidate count (final K=5)",
           xlabel="Candidate K", ylabel="Recall@5", ylim=(0, 1.04))
    if ax.lines:
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No answerable queries", transform=ax.transAxes, ha="center")
    _save(fig, path / "candidate_count.svg")


def _display(value: float | None, precision: int = 3) -> str:
    return f"{value:.{precision}f}" if value is not None else "—"


def write_report(report: dict, output: Path) -> None:
    provenance = report["provenance"]
    dataset = provenance["dataset"]
    reranker = provenance["reranker"]
    experiments = list(report["experiments"].items())
    baseline = experiments[0][1]["summary"]
    chunks = provenance["corpus"]["chunk_count"]
    lines = [
        "# Comparative retrieval benchmark", "",
        f"Dataset **{dataset['version']}** ({dataset['split']}), {chunks} indexed chunks, "
        f"{baseline['query_count']} queries ({baseline['answerable_count']} answerable).",
        f"Run at {provenance['timestamp_utc']}. Embeddings on **{provenance['embedding_device']}**, "
        f"Cross-Encoder on **{reranker['initial_device']}** (final device **{reranker['final_device']}**).",
        "",
        "## Measurements", "",
        "| Run | Candidates | Final K | Re-ranked | P@K | R@K | MRR | MRR@K | nDCG@K | Hit@K | Candidate recall | Vector mean ms | Re-rank mean ms | Total P50 ms | Total P95 ms | Failures | Fallbacks |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, item in experiments:
        cfg = item["configuration"]
        summary = item["summary"]
        quality = [summary[field] for field in (
            "precision_at_k", "recall_at_k", "mrr", "mrr_at_k", "ndcg_at_k", "hit_rate_at_k", "candidate_recall",
        )]
        latency = [summary["retrieval_ms"]["mean"], summary["reranking_ms"]["mean"],
                   summary["total_ms"]["p50"], summary["total_ms"]["p95"]]
        rates = [f"{summary['reranking_failure_rate']:.1%}", f"{summary['fallback_rate']:.1%}"]
        values = [name, str(cfg["candidates"]), str(cfg["final_k"]), "Yes" if cfg["rerank"] else "No",
                  *map(_display, quality), *(_display(value, 2) for value in latency), *rates]
        lines.append("| " + " | ".join(values) + " |")

    lines.extend(["", "## Paired changes", ""])
    for pair in report["paired_comparisons"]:
        counts = Counter(row["classification"] for row in pair["queries"])
        change = pair["quality_deltas"]["ndcg_at_k"]["absolute"]
        added = pair["added_total_ms"]["mean"]["absolute"]
        lines.append(
            f"- **{pair['baseline']} → {pair['reranked']}**. nDCG@K change {_display(change)}. "
            f"Added mean latency {_display(added, 2)} ms. "
            f"{counts['improved']} improved, {counts['regressed']} regressed, "
            f"{counts['unchanged']} unchanged, {counts['candidate_pool_miss']} missed by vector retrieval."
        )

    warmup = report["warmup"]
    first_rank = next((row["reranking_ms"] for row in warmup if row["reranking_ms"] is not None), None)
    candidate_limit = report["candidate_limit_example"]
    lines.extend([
        "",
        "Inspect [per-query results](per_query_results.csv) for ranking changes and "
        "[paired and category breakdowns](comparison.json) for absolute and relative deltas.",
        "Re-ranking is a permutation of the vector candidate pool. When it contains zero relevant "
        "chunks, both methods receive zero Recall@K and Hit@K.",
        *(
            [f"In a separate one-candidate check, query `{candidate_limit['id']}` retrieved "
             f"`{candidate_limit['candidate_ids'][0]}`, outside its relevance judgments. "
             f"Re-ranked Recall@1 was {_display(candidate_limit['recall_at_k'])}."]
            if candidate_limit else []
        ),
        "",
        "## Timing protocol",
        "",
        f"Embedding initialization took {provenance['embedding_model_init_ms']:.2f} ms, index build took "
        f"{provenance['index_build_ms']:.2f} ms, and Cross-Encoder initialization took "
        f"{reranker['initialization_ms']:.2f} ms. The first retrieval after index build took "
        f"{warmup[0]['retrieval_ms']:.2f} ms and first scoring after loading weights took "
        f"{_display(first_rank, 2)} ms. These are separate from the warm table.",
        f"After one warmup query per candidate count, the run made {report['repeats']} serial passes "
        "over all queries, rotating the starting query and candidate size. Each pass shares one "
        "vector retrieval per query and candidate size across variants. Top-5 and Top-10 variants "
        "at N=20 share the scoring measurement. Total time is vector retrieval plus scoring, "
        "with vector-only scoring defined as zero. File I/O, report generation, context assembly "
        "and Ollama generation are outside warm timing.",
        "Quality uses the first warm ranking per query. Latency and failure statistics use every "
        "warm sample. Changes use nDCG@K with an absolute tolerance of 1e-12. Relative deltas are "
        "null when the baseline is zero or undefined.",
        "",
        "## Limitations",
        "",
        f"- {baseline['unanswerable_count']} queries have no positively judged chunks. "
        "They are excluded from ranking averages and tracked separately in the exports.",
        "- Chroma caps retrieval at the corpus size. Requested candidate counts above that size "
        "cannot show the scaling behavior of a larger index.",
        "- These are descriptive results for one environment. Repeated runs can show latency "
        "variation due to process scheduling and cache state.",
    ])
    if dataset["split"] == "smoke":
        lines.append("- The judgments are smoke fixtures without independent review. "
                     "Use a human-validated multi-document corpus and held-out queries for empirical conclusions.")
    lines.extend(["", "## Plots", ""])
    for name, label in (
        ("recall", "Recall"), ("precision", "Precision"), ("mrr", "MRR"), ("ndcg", "nDCG"),
        ("latency", "Latency"), ("quality_vs_latency", "Quality versus latency"),
        ("candidate_count", "Candidate counts"),
    ):
        lines.append(f"- [{label}](plots/{name}.svg)")
    (output / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    output = output / "plots"
    output.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({"svg.hashsalt": "agentic-rag-benchmark"}):
        _plot_metrics(experiments, output)
        _plot_performance(experiments, output)
