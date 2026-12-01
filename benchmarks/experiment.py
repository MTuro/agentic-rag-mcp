"""Shared reproducible setup and export for retrieval experiments."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

from benchmarks.dataset import DEFAULT_DATASET, Dataset, load_dataset, validate_corpus
from config import PROJECT_ROOT
from rag.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from rag.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingEncoder, load_embedding_model
from rag.ingest import ingest_documents
from rag.vector_store import managed_collection


DEFAULT_OUTPUT = Path("benchmarks/results")


@dataclass(frozen=True)
class ExperimentIndex:
    dataset: Dataset
    model: EmbeddingEncoder
    collection: Collection
    provenance: dict


def common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--embedding-revision")
    parser.add_argument("--threads", type=int, default=1)


def corpus_fingerprint(collection: Collection) -> str:
    indexed = collection.get(include=["documents", "metadatas"])
    records = sorted(zip(indexed["ids"], indexed["documents"], indexed["metadatas"], strict=True))
    return sha256(json.dumps(records, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _cpu_name() -> str:
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


@contextmanager
def experiment_index(args: argparse.Namespace) -> Iterator[ExperimentIndex]:
    import torch

    if args.threads < 1:
        raise ValueError("--threads must be positive.")
    dataset = load_dataset(args.dataset)
    torch.set_num_threads(args.threads)
    timestamp = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    model = load_embedding_model(device=args.embedding_device, revision=args.embedding_revision)
    embedding_init_ms = (perf_counter() - started) * 1000
    with TemporaryDirectory(prefix="rag-experiment-") as scratch:
        started = perf_counter()
        with managed_collection(project_root=Path(scratch)) as collection:
            yield _index_data(args, dataset, model, collection, timestamp, embedding_init_ms, started)


def _index_data(
    args: argparse.Namespace, dataset: Dataset, model: SentenceTransformer, collection: Collection,
    timestamp: str, embedding_init_ms: float, started: float,
) -> ExperimentIndex:
    import torch

    ids = ingest_documents(
        collection, path=dataset.corpus, project_root=PROJECT_ROOT, model=model,
        chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
    )
    index_build_ms = (perf_counter() - started) * 1000
    if not ids:
        raise ValueError("The experiment corpus contains no indexable chunks.")
    fingerprint = corpus_fingerprint(collection)
    validate_corpus(dataset, set(ids), fingerprint)

    device = str(model.device)
    status = _git("status", "--porcelain")
    provenance = {
        "timestamp_utc": timestamp,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "embedding_revision": getattr(model[0].auto_model.config, "_commit_hash", None)
        or args.embedding_revision,
        "embedding_device": device,
        "embedding_model_init_ms": embedding_init_ms,
        "index_build_ms": index_build_ms,
        "vector_db": {"engine": "ChromaDB", "collection": collection.name,
                      "configuration": collection.configuration, "index": "fresh temporary persistent"},
        "dataset": {"version": dataset.version, "split": dataset.split, "sha256": dataset.sha256},
        "corpus": {"path": dataset.corpus, "sha256": fingerprint, "chunk_count": len(ids)},
        "chunking": {"size": args.chunk_size, "overlap": args.chunk_overlap, "units": "characters"},
        "hardware": {
            "platform": platform.platform(), "machine": platform.machine(),
            "cpu": _cpu_name(),
            "logical_cpus": os.cpu_count(), "torch_threads": args.threads,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        },
        "software": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("chromadb", "sentence-transformers", "transformers", "torch")},
        },
    }
    return ExperimentIndex(dataset, model, collection, provenance)


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})
