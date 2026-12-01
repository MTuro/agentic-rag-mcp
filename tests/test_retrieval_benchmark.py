"""A paired benchmark can score and serialize a complete offline retrieval run."""

import csv
import json

import pytest

from benchmarks.compare import EXPERIMENTS, compare, exports
from benchmarks.dataset import Dataset, Query
from config import RerankerSettings
from rag.chunking import Chunk
from rag.embeddings import EmbeddedChunk
from rag.reranker import CrossEncoderReranker
from rag.retriever import retrieve_vector_chunks
from rag.vector_store import SearchResult, managed_collection, upsert_chunks


class Encoder:
    def encode(self, sentences, **kwargs):
        return [[1, 0] for _ in sentences]


class Scorer:
    def predict(self, pairs, **kwargs):
        return [int(text) for _, text in pairs]


def test_benchmark_shares_chroma_pools_and_exports_measured_results(tmp_path):
    dataset = Dataset("test", "smoke", "docs", "", (
        Query("gain", "improve", "technical", {"d9": 1}),
        Query("loss", "regress", "technical", {"d0": 2}),
        Query("miss", "candidate absent", "factual", {"d11": 1}),
        Query("unknown", "unsupported question", "unanswerable", {}),
    ))
    calls = []
    with managed_collection(project_root=tmp_path) as collection:
        upsert_chunks(collection, [
            EmbeddedChunk(Chunk(str(i), {"source": "test"}), [6 - i, 1])
            for i in range(12)
        ], ids=[f"d{i}" for i in range(12)])

        def retrieve(query, top_n):
            calls.append((query, top_n))
            return retrieve_vector_chunks(query, collection, model=Encoder(), top_k=top_n)

        reranker = CrossEncoderReranker(RerankerSettings(device="cpu"), factory=lambda *args: Scorer())
        result = compare(dataset, retrieve, reranker, repeats=3)

    warm_calls = [call for call in calls if call[1] != 1]
    assert len(warm_calls) == 4 + 3 * 4 * len(dataset.queries)
    assert list(result["experiments"]) == [experiment.id for experiment in EXPERIMENTS]
    assert result["experiments"]["E3"]["summary"]["sample_count"] == 12
    assert result["experiments"]["E3"]["summary"]["by_category"]["unanswerable"]["ndcg_at_k"] is None
    assert result["experiments"]["E3"]["summary"]["candidate_pool_misses"] == 1
    assert result["experiments"]["E5"]["summary"]["candidate_pool_misses"] == 0
    pair = result["paired_comparisons"][0]
    cases = {row["id"]: row for row in pair["queries"]}
    assert cases["gain"]["classification"] == "improved"
    assert cases["gain"]["quality_deltas"]["recall_at_k"]["relative_pct"] is None
    assert cases["loss"]["classification"] == "regressed"
    assert cases["miss"]["classification"] == "candidate_pool_miss"
    assert cases["unknown"]["classification"] == "unanswerable"
    miss = result["experiments"]["E3"]["queries"][2]
    assert "d11" not in miss["candidate_ids"]
    assert miss["candidate_recall"] == miss["recall_at_k"] == miss["hit_rate_at_k"] == 0
    assert result["candidate_limit_example"]["recall_at_k"] == 0

    exports(result, tmp_path)
    parsed = json.loads((tmp_path / "comparison.json").read_text())
    assert parsed["experiments"]["E3"]["queries"][2]["candidate_ids"] == miss["candidate_ids"]
    with (tmp_path / "comparison.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 9
    with (tmp_path / "per_query_results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9 * len(dataset.queries)
    assert any(row["classification"] == "candidate_pool_miss" for row in rows)


def test_failure_rate_uses_every_repeat_and_vector_rank_remains_intact():
    dataset = Dataset("test", "smoke", "docs", "", (Query("one", "question", "technical", {"a": 1}),))
    result = SearchResult("a", Chunk("document", {"source": "test"}), 0.0)

    class BrokenScorer:
        def predict(self, pairs, **kwargs):
            raise RuntimeError("injected fault")

    reranker = CrossEncoderReranker(RerankerSettings(device="cpu"), factory=lambda *args: BrokenScorer())
    report = compare(dataset, lambda *_: [result], reranker, repeats=2)
    assert report["experiments"]["E3"]["summary"]["reranking_failure_rate"] == 1
    assert report["experiments"]["E3"]["summary"]["fallback_rate"] == 1
    assert report["experiments"]["E3"]["summary"]["recall_at_k"] == 1
    assert report["experiments"]["E2"]["summary"]["reranking_failure_rate"] == 0
    assert report["experiments"]["E2"]["summary"]["total_ms"] == report["experiments"]["E2"]["summary"]["retrieval_ms"]
    assert report["experiments"]["E3"]["queries"][0]["final_ranking"] == ["a"]
    assert report["paired_comparisons"][0]["quality_deltas"]["ndcg_at_k"] == {
        "absolute": 0, "relative_pct": 0,
    }


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_benchmark_rejects_invalid_repeats(value):
    with pytest.raises(ValueError, match="positive integer"):
        compare(None, None, None, repeats=value)
