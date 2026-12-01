"""Offline re-ranking, recovery, and MCP integration tests."""

from concurrent.futures import ThreadPoolExecutor

import anyio
from mcp import Client
import pytest
import sentence_transformers
import torch

from config import RerankerSettings
from mcp_client import client as mcp_client
from mcp_server.server import mcp
from rag import answer, embeddings, retriever, vector_store
from rag.chunking import Chunk
from rag.embeddings import EmbeddedChunk
from rag.reranker import CrossEncoderReranker, NoOpReranker, RerankedResult, RerankingError, run_reranker
from rag.vector_store import SearchResult, open_collection, upsert_chunks


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Scorer:
    def __init__(self, returned):
        self.returned = returned
        self.calls = []

    def predict(self, pairs, *, batch_size, show_progress_bar):
        self.calls.append((pairs, batch_size, show_progress_bar))
        if isinstance(self.returned, Exception):
            raise self.returned
        return self.returned


class Encoder:
    def encode(self, sentences, **kwargs):
        return [[1, 0] for _ in sentences]


@pytest.fixture
def corpus(tmp_path):
    collection = open_collection(project_root=tmp_path)
    upsert_chunks(collection, [
        EmbeddedChunk(Chunk("nearest vector", {"source": "nearest"}), [1, 0]),
        EmbeddedChunk(Chunk("best passage", {"source": "best"}), [0, 1]),
    ], ids=["nearest", "best"])
    return collection


@pytest.fixture
def candidates():
    return [
        SearchResult("first", Chunk("first", {"source": "one"}), 0.1),
        SearchResult("second", Chunk("second", {"source": "two"}), 0.2),
        SearchResult("third", Chunk("third", {"source": "three"}), 0.3),
    ]


@pytest.mark.parametrize("values", [
    {"RERANKER_DEVICE": "tpu"}, {"RERANKER_CANDIDATE_K": "4"},
    {"RERANKER_TOP_K": "0"}, {"RERANKER_BATCH_SIZE": "bad"},
    {"RERANKER_ENABLED": "maybe"}, {"RERANKER_MODEL": "  "},
    {"RERANKER_MAX_LENGTH": "3"},
])
def test_invalid_settings(monkeypatch, values):
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="RERANKER_"):
        RerankerSettings.from_env()


def test_batch_ties_metadata_scores_and_concurrent_reuse(candidates):
    settings = RerankerSettings(device="cpu", batch_size=6)
    scorer = Scorer([0, 2, 2])
    loads = []

    def factory(received, device):
        loads.append((received, device))
        return scorer

    cross_encoder = CrossEncoderReranker(settings, factory=factory)
    assert NoOpReranker().rank("query", candidates) == candidates
    with ThreadPoolExecutor(2) as workers:
        rankings = list(workers.map(lambda _: cross_encoder.rank("query", candidates), range(2)))

    assert loads == [(settings, "cpu")]
    assert scorer.calls == [([("query", item.chunk.content) for item in candidates], 6, False)] * 2
    for ranked in rankings:
        assert [item.chunk_id for item in ranked] == ["second", "third", "first"]
        assert [item.distance for item in ranked] == [0.2, 0.3, 0.1]
        assert [item.rerank_score for item in ranked] == [2, 2, 0]
        assert ranked[0].chunk is candidates[1].chunk
    assert all(not isinstance(item, RerankedResult) for item in candidates)


def test_model_native_input_limit_caps_the_configured_limit(monkeypatch, candidates):
    scorer = Scorer([0, 1, 2])
    scorer.max_seq_length = 128
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", lambda *args, **kwargs: scorer)
    ranker = CrossEncoderReranker(RerankerSettings(device="cpu", max_length=256))
    ranker.rank("query", candidates)
    assert scorer.max_seq_length == ranker.max_length == 128


@pytest.mark.parametrize(("fault", "category"), [
    (RuntimeError("predict failed"), "inference"),
    (TimeoutError("timed out"), "timeout"),
    ([1, 2], "invalid_model_output"),
    ([1, float("nan"), 2], "invalid_model_output"),
    ([[1], [2], [3]], "invalid_model_output"),
])
def test_failures_keep_original_ranking(candidates, fault, category, caplog):
    ranker = CrossEncoderReranker(
        RerankerSettings(device="cpu"), factory=lambda *args: Scorer(fault),
    )
    outcome = run_reranker(ranker, "query", candidates, fallback_enabled=True)
    assert outcome.results == candidates
    assert outcome.failure == category
    assert outcome.fallback
    event = caplog.records[-1]
    assert (event.failure_category, event.rerank_device, event.candidate_count) == (category, "cpu", 3)
    assert event.duration_ms >= 0
    with pytest.raises(RerankingError, match=category):
        run_reranker(ranker, "query", candidates, fallback_enabled=False)


def test_load_failure_empty_pool_and_invalid_candidate(candidates):
    def fail(*args):
        raise OSError("model unavailable")

    ranker = CrossEncoderReranker(RerankerSettings(device="cpu"), factory=fail)
    assert run_reranker(ranker, "query", [], fallback_enabled=True).results == []
    bad = [SearchResult("a", Chunk(" ", {"source": "a"}), 0.5)]
    assert run_reranker(ranker, "query", bad, fallback_enabled=True).failure == "invalid_candidate"
    assert run_reranker(ranker, "query", candidates, fallback_enabled=True).failure == "model_load"


def test_cuda_oom_preserves_this_ranking_then_uses_cpu(monkeypatch, candidates):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    devices = []

    def factory(settings, device):
        devices.append(device)
        output = torch.cuda.OutOfMemoryError("simulated") if device == "cuda:0" else [1, 2, 3]
        return Scorer(output)

    ranker = CrossEncoderReranker(RerankerSettings(), factory=factory)
    failed = run_reranker(ranker, "query", candidates, fallback_enabled=True)
    assert failed.results == candidates
    assert failed.failure == "gpu_out_of_memory"
    assert failed.device == "cuda:0"
    recovered = run_reranker(ranker, "query", candidates, fallback_enabled=True)
    assert recovered.device == "cpu"
    assert recovered.results[0].chunk_id == "third"
    assert devices == ["cuda:0", "cpu"]


def test_unavailable_cuda_can_select_cpu(monkeypatch, candidates):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ranker = CrossEncoderReranker(
        RerankerSettings(device="cuda:4"), factory=lambda *args: Scorer([1, 2, 3]),
    )
    assert run_reranker(ranker, "query", candidates, fallback_enabled=True).device == "cpu"


def test_existing_retriever_with_both_modes(corpus):
    settings = RerankerSettings(enabled=True, top_k=1, candidate_k=2, device="cpu")
    ranker = CrossEncoderReranker(settings, factory=lambda *args: Scorer([0, 2]))
    disabled = retriever.retrieve_chunks(
        "query", corpus, model=Encoder(), top_k=1, settings=RerankerSettings(), reranker=ranker,
    )
    assert [item.chunk_id for item in disabled] == ["nearest"]
    assert not isinstance(disabled[0], RerankedResult)
    enabled = retriever.retrieve_chunks("query", corpus, model=Encoder(), settings=settings, reranker=ranker)
    assert [item.chunk_id for item in enabled] == ["best"]
    assert enabled[0].distance > disabled[0].distance
    assert enabled[0].rerank_score == 2
    ranker = CrossEncoderReranker(settings, factory=lambda *args: Scorer(RuntimeError("offline")))
    recovered = retriever.retrieve_chunks("query", corpus, model=Encoder(), settings=settings, reranker=ranker)
    assert recovered == disabled


@pytest.mark.anyio
async def test_reranking_flows_through_real_mcp_search_docs(corpus, monkeypatch):
    monkeypatch.setenv("RERANKER_ENABLED", "true")
    monkeypatch.setenv("RERANKER_TOP_K", "1")
    monkeypatch.setenv("RERANKER_CANDIDATE_K", "2")
    settings = RerankerSettings(device="cpu")
    ranker = CrossEncoderReranker(settings, factory=lambda *args: Scorer([0, 2]))
    monkeypatch.setattr(retriever, "shared_reranker", lambda settings: ranker)
    monkeypatch.setattr(embeddings, "load_embedding_model", Encoder)
    monkeypatch.setattr(vector_store, "open_collection", lambda: corpus)
    observed = []
    monkeypatch.setattr(answer, "chat", lambda messages: observed.append(messages) or "grounded answer")

    with anyio.fail_after(15):
        async with Client(mcp, mode="legacy", raise_exceptions=True) as client:
            result = await client.call_tool("search_docs", {"query": "query"})
    assert not result.is_error
    assert result.structured_content["result"] == "grounded answer"
    assert "best passage" in observed[0][1]["content"]
    assert "nearest vector" not in observed[0][1]["content"]


def test_stdio_forwards_settings(monkeypatch):
    monkeypatch.setenv("RERANKER_ENABLED", "true")
    monkeypatch.setenv("RERANKER_DEVICE", "cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(mcp_client, "Client", lambda parameters, **kwargs: parameters)
    parameters = mcp_client.connect()
    assert parameters.env["RERANKER_ENABLED"] == "true"
    assert parameters.env["RERANKER_DEVICE"] == "cpu"
    assert parameters.env["HF_HUB_OFFLINE"] == "1"
