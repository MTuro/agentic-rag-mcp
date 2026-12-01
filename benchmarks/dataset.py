"""Read versioned chunk-level relevance judgments."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path


DEFAULT_DATASET = Path(__file__).parent / "datasets" / "smoke-v1.json"


@dataclass(frozen=True)
class Query:
    id: str
    query: str
    category: str
    relevance: dict[str, int]
    notes: str = ""


@dataclass(frozen=True)
class Dataset:
    version: str
    split: str
    corpus: str
    sha256: str
    queries: tuple[Query, ...]
    corpus_sha256: str | None = None


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}.")
        result[key] = value
    return result


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string.")
    return value


def load_dataset(path: Path) -> Dataset:
    content = path.read_bytes()
    data = json.loads(content, object_pairs_hook=_unique_object)
    if not isinstance(data, dict):
        raise ValueError("Dataset must be an object.")
    version = _text(data.get("version"), "Dataset version")
    split = data.get("split")
    if split not in ("smoke", "development", "evaluation"):
        raise ValueError("Dataset split must be smoke, development, or evaluation.")
    corpus = _text(data.get("corpus"), "Corpus path")
    corpus_hash = data.get("corpus_sha256")
    if corpus_hash is not None and (
        not isinstance(corpus_hash, str) or len(corpus_hash) != 64
        or any(char not in "0123456789abcdef" for char in corpus_hash)
    ):
        raise ValueError("corpus_sha256 must be a lowercase SHA-256 digest.")
    records = data.get("queries")
    if not isinstance(records, list) or not records:
        raise ValueError("Dataset queries must be a non-empty array.")

    queries: list[Query] = []
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each query must be an object.")
        query_id = _text(record.get("id"), "Query ID")
        if query_id in seen:
            raise ValueError(f"Duplicate query ID: {query_id!r}.")
        seen.add(query_id)
        relevance = record.get("relevance")
        if not isinstance(relevance, dict) or any(
            not chunk.strip() or type(grade) is not int or not 0 <= grade <= 31
            for chunk, grade in relevance.items()
        ):
            raise ValueError(f"Query {query_id!r} requires chunk IDs and integer grades from 0 to 31.")
        notes = record.get("notes", "")
        if not isinstance(notes, str):
            raise ValueError(f"Notes for {query_id!r} must be a string.")
        queries.append(Query(query_id, _text(record.get("query"), "Query text"),
                             _text(record.get("category"), "Category"), relevance, notes))
    return Dataset(version, split, corpus, sha256(content).hexdigest(), tuple(queries), corpus_hash)


def validate_corpus(dataset: Dataset, chunk_ids: set[str], corpus_hash: str) -> None:
    if dataset.corpus_sha256 is not None and dataset.corpus_sha256 != corpus_hash:
        raise ValueError("The indexed corpus fingerprint differs from the dataset fingerprint.")
    for query in dataset.queries:
        missing = query.relevance.keys() - chunk_ids
        if missing:
            raise ValueError(f"Query {query.id!r} refers to unknown chunk IDs: {sorted(missing)}.")
