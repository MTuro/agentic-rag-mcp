"""Score retrieved chunks with an optional local Cross-Encoder."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import logging
from math import isfinite
from numbers import Real
from threading import Lock
from time import perf_counter
from typing import Protocol

from config import RerankerSettings
from rag.vector_store import SearchResult


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RerankedResult(SearchResult):
    """A vector result with its independently calculated Cross-Encoder score."""

    rerank_score: float


class Reranker(Protocol):
    @property
    def device(self) -> str: ...

    def rank(self, query: str, candidates: Sequence[SearchResult]) -> list[SearchResult]: ...


class NoOpReranker:
    device = "none"

    def rank(self, query: str, candidates: Sequence[SearchResult]) -> list[SearchResult]:
        return list(candidates)


class PairScorer(Protocol):
    def predict(
        self, pairs: list[tuple[str, str]], *, batch_size: int, show_progress_bar: bool
    ) -> object: ...


def _load_scorer(settings: RerankerSettings, device: str) -> PairScorer:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(
        settings.model, device=device, revision=settings.revision, trust_remote_code=False,
    )
    supported = model.max_seq_length
    model.max_seq_length = min(settings.max_length, supported) if supported else settings.max_length
    return model


def _device(requested: str) -> str:
    if requested == "cpu":
        return requested
    import torch

    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    index = int(requested.split(":")[1]) if ":" in requested else 0
    if torch.cuda.is_available() and index < torch.cuda.device_count():
        return f"cuda:{index}"
    raise RerankingError("device_unavailable", requested)


class RerankingError(RuntimeError):
    def __init__(self, category: str, device: str):
        super().__init__(f"Re-ranking failed ({category}) on {device}.")
        self.category = category
        self.device = device


class CrossEncoderReranker:
    """Lazily initialize one scorer and serialize access to its inference state."""

    def __init__(
        self, settings: RerankerSettings,
        *, factory: Callable[[RerankerSettings, str], PairScorer] = _load_scorer,
    ) -> None:
        self.settings = settings
        self.device = settings.device
        self.revision: str | None = settings.revision
        self.max_length = settings.max_length
        self._factory = factory
        self._scorer: PairScorer | None = None
        self._force_cpu = False
        self._lock = Lock()

    def _load(self) -> PairScorer:
        if self._scorer is not None:
            return self._scorer
        try:
            self.device = "cpu" if self._force_cpu else _device(self.settings.device)
        except RerankingError:
            if not self.settings.fallback_enabled:
                raise
            self.device = "cpu"
            logger.warning(
                "rerank_device_fallback category=device_unavailable device=cpu "
                "requested_device=%s fallback=cpu duration_ms=0 candidate_count=0",
                self.settings.device,
                extra={"failure_category": "device_unavailable", "rerank_device": "cpu",
                       "fallback": "cpu", "duration_ms": 0, "candidate_count": 0},
            )

        try:
            self._scorer = self._factory(self.settings, self.device)
        except Exception as exc:
            raise self._error(exc, "model_load") from exc

        config = getattr(getattr(self._scorer, "model", None), "config", None)
        self.revision = getattr(config, "_commit_hash", None) or self.settings.revision
        self.max_length = getattr(self._scorer, "max_seq_length", self.settings.max_length)
        return self._scorer

    def _error(self, exc: Exception, default: str) -> RerankingError:
        import torch

        category = default
        if isinstance(exc, TimeoutError):
            category = "timeout"
        elif isinstance(exc, torch.cuda.OutOfMemoryError) and self.device.startswith("cuda"):
            category = "gpu_out_of_memory"
            if self.settings.fallback_enabled:
                self._scorer = None
                self._force_cpu = True
        return RerankingError(category, self.device)

    def initialize(self) -> None:
        """Load model weights explicitly when measuring a cold start."""
        with self._lock:
            self._load()

    def rank(self, query: str, candidates: Sequence[SearchResult]) -> list[SearchResult]:
        if not candidates:
            return []
        if any(not isinstance(item.chunk.content, str) or not item.chunk.content.strip()
               for item in candidates):
            raise RerankingError("invalid_candidate", self.device)
        pairs = [(query, item.chunk.content) for item in candidates]

        with self._lock:
            scorer = self._load()
            try:
                scores = scorer.predict(
                    pairs, batch_size=self.settings.batch_size, show_progress_bar=False,
                )
            except Exception as exc:
                raise self._error(exc, "inference") from exc

            if hasattr(scores, "tolist"):
                scores = scores.tolist()
            if not isinstance(scores, (list, tuple)) or len(scores) != len(candidates) or any(
                isinstance(score, bool) or not isinstance(score, Real) or not isfinite(score)
                for score in scores
            ):
                raise RerankingError("invalid_model_output", self.device)

        ranked = [RerankedResult(item.chunk_id, item.chunk, item.distance, float(score))
                  for item, score in zip(candidates, scores, strict=True)]
        # Python's sort retains vector order for equal Cross-Encoder scores.
        ranked.sort(key=lambda item: item.rerank_score, reverse=True)
        return list(ranked)


@dataclass(frozen=True)
class RerankRun:
    results: list[SearchResult]
    duration_ms: float
    device: str
    failure: str | None = None
    fallback: bool = False


def run_reranker(
    reranker: Reranker, query: str, candidates: Sequence[SearchResult], *, fallback_enabled: bool
) -> RerankRun:
    if not candidates:
        return RerankRun([], 0.0, reranker.device)

    start = perf_counter()
    try:
        ranked = reranker.rank(query, candidates)
    except Exception as exc:
        elapsed = (perf_counter() - start) * 1000
        category = exc.category if isinstance(exc, RerankingError) else "unexpected"
        device = exc.device if isinstance(exc, RerankingError) else reranker.device
        logger.warning(
            "rerank_failure category=%s device=%s fallback=%s duration_ms=%.3f candidate_count=%d",
            category, device, fallback_enabled, elapsed, len(candidates),
            extra={"failure_category": category, "rerank_device": device,
                   "fallback": fallback_enabled, "duration_ms": elapsed, "candidate_count": len(candidates)},
            exc_info=True,
        )
        if not fallback_enabled:
            raise
        return RerankRun(list(candidates), elapsed, device, category, fallback=True)
    return RerankRun(ranked, (perf_counter() - start) * 1000, reranker.device)


_model_cache_lock = Lock()


@lru_cache(maxsize=1)
def _shared_reranker(settings: RerankerSettings) -> CrossEncoderReranker:
    return CrossEncoderReranker(settings)


def shared_reranker(settings: RerankerSettings) -> CrossEncoderReranker:
    with _model_cache_lock:
        return _shared_reranker(settings)
