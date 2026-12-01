from math import log2
import json

import pytest

from benchmarks.dataset import Dataset, Query, load_dataset, validate_corpus
from benchmarks.evaluate import evaluate
from benchmarks.metrics import latency_summary, ranking_metrics
from rag.chunking import Chunk
from rag.vector_store import SearchResult


def test_hand_calculated_ranking_metrics():
    measured = ranking_metrics(["other", "a", "a", "b"], {"a": 1, "b": 2, "c": 1}, 3)
    assert measured == pytest.approx({
        "precision_at_k": 2 / 3,
        "recall_at_k": 2 / 3,
        "mrr": 1 / 2,
        "mrr_at_k": 1 / 2,
        "ndcg_at_k": (1 / log2(3) + 3 / 2) / (3 + 1 / log2(3) + 1 / 2),
        "hit_rate_at_k": 1,
    })


def test_cutoff_without_compressing_nonrelevant_ranks():
    beyond_cutoff = ranking_metrics(["zero", "a"], {"a": 1, "zero": 0}, 1)
    assert beyond_cutoff["mrr"] == 0.5
    assert beyond_cutoff["mrr_at_k"] == 0
    assert beyond_cutoff["hit_rate_at_k"] == 0


def test_short_empty_and_unanswerable_rankings():
    assert ranking_metrics(["a"], {"a": 1}, 5)["precision_at_k"] == 0.2
    assert set(ranking_metrics([], {"a": 1}, 5).values()) == {0}
    assert set(ranking_metrics(["a"], {"a": 0}, 5).values()) == {None}
    assert set(ranking_metrics([], {}, 5).values()) == {None}


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="positive integer"):
        ranking_metrics([], {}, k)


def test_latency_hand_calculated():
    assert latency_summary([10, 20, 30]) == {"mean": 20, "p50": 20, "p95": 29}
    assert latency_summary([10]) == {"mean": 10, "p50": 10, "p95": 10}
    assert set(latency_summary([]).values()) == {None}


def test_dataset_validation(tmp_path):
    path = tmp_path / "dataset.json"
    row = {"id": "a", "query": "Model?", "category": "technical", "relevance": {"found": 2}}
    doc = {"version": "1", "split": "development", "corpus": "docs", "queries": [row]}
    path.write_text(json.dumps(doc))
    dataset = load_dataset(path)
    assert dataset.queries[0].relevance == {"found": 2}
    with pytest.raises(ValueError, match="unknown chunk IDs"):
        validate_corpus(dataset, {"other"}, "hash")
    doc["queries"].append(row)
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Duplicate query ID"):
        load_dataset(path)
    doc["queries"].pop()
    row["relevance"]["found"] = True
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="integer grades"):
        load_dataset(path)
    path.write_text('{"version": "1", "version": "2"}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_dataset(path)


def test_evaluation_excludes_unanswerable_queries_and_tracks_empty_hits():
    dataset = Dataset("test", "smoke", "docs", "", (
        Query("hit", "Which model?", "technical", {"a": 1}),
        Query("miss", "What setting?", "technical", {"b": 1}),
        Query("unknown", "Unknown?", "unanswerable", {}),
    ))
    result = SearchResult("a", Chunk("model", {"source": "doc"}), 0.1)
    report = evaluate(dataset, lambda query, k: [] if query == "What setting?" else [result], k=2)
    assert report["mrr"] == 0.5
    assert report["precision_at_k"] == 0.25
    assert report["unanswerable_returned_results"] == 1
    assert report["queries"][-1]["recall_at_k"] is None
