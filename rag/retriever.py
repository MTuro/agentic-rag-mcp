"""Embed questions, retrieve nearest chunks, and optionally re-rank them."""

from enum import Enum

from chromadb.api.models.Collection import Collection

from config import RerankerSettings
from rag.chunking import Chunk
from rag.embeddings import EmbeddingEncoder, embed_chunks
from rag.reranker import Reranker, run_reranker, shared_reranker
from rag.vector_store import SearchResult, query_chunks


class DefaultLimit(Enum):
    AUTO = "auto"


DEFAULT_LIMIT = DefaultLimit.AUTO


def retrieve_vector_chunks(
    question: str,
    collection: Collection,
    *,
    model: EmbeddingEncoder,
    top_k: int = 3,
) -> list[SearchResult]:
    """Return vector candidates in Chroma order."""
    if not isinstance(question, str):
        raise TypeError("question must be a string.")
    if not question.strip():
        raise ValueError("question must not be empty or whitespace.")
    _validate_top_k(top_k)

    query_chunk = Chunk(content=question, metadata={"kind": "query"})
    query_vector = embed_chunks([query_chunk], model=model)[0].vector
    return query_chunks(collection, query_vector, top_k=top_k)


def _validate_top_k(top_k: int) -> None:
    if type(top_k) is not int:
        raise TypeError("top_k must be an integer, not a boolean.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")


def retrieve_chunks(
    question: str,
    collection: Collection,
    *,
    model: EmbeddingEncoder,
    top_k: int | DefaultLimit = DEFAULT_LIMIT,
    settings: RerankerSettings | None = None,
    reranker: Reranker | None = None,
) -> list[SearchResult]:
    """Return final evidence, with vector-only retrieval as the default."""
    settings = settings if settings is not None else RerankerSettings.from_env()
    if top_k is DEFAULT_LIMIT:
        top_k = settings.top_k if settings.enabled else 3
    if not settings.enabled:
        return retrieve_vector_chunks(question, collection, model=model, top_k=top_k)

    _validate_top_k(top_k)
    candidates = retrieve_vector_chunks(
        question, collection, model=model, top_k=max(top_k, settings.candidate_k),
    )
    if not candidates:
        return candidates
    strategy = reranker if reranker is not None else shared_reranker(settings)
    ranked = run_reranker(strategy, question, candidates, fallback_enabled=settings.fallback_enabled)
    return ranked.results[:top_k]
