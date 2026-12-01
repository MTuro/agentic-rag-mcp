"""Central application configuration."""

import os
from dataclasses import dataclass
from pathlib import Path
import re


_REPOSITORY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", _REPOSITORY_ROOT)).expanduser().resolve()

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, str(default)).strip().lower()
    if value in {"true", "1"}:
        return True
    if value in {"false", "0"}:
        return False
    raise ValueError(f"{name} must be true, false, 1 or 0.")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc


@dataclass(frozen=True)
class RerankerSettings:
    enabled: bool = False
    model: str = DEFAULT_RERANKER_MODEL
    device: str = "auto"
    candidate_k: int = 20
    top_k: int = 5
    batch_size: int = 16
    fallback_enabled: bool = True
    max_length: int = 512
    revision: str | None = None

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("RERANKER_MODEL must not be blank.")
        if not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", self.device):
            raise ValueError("RERANKER_DEVICE must be auto, cpu, cuda, or cuda:<index>.")
        for name in ("candidate_k", "top_k", "batch_size", "max_length"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"RERANKER_{name.upper()} must be a positive integer.")
        if self.max_length < 4:
            raise ValueError("RERANKER_MAX_LENGTH must be at least 4.")
        if self.candidate_k < self.top_k:
            raise ValueError("RERANKER_CANDIDATE_K must be at least RERANKER_TOP_K.")

    @classmethod
    def from_env(cls) -> "RerankerSettings":
        defaults = cls()
        return cls(
            enabled=_env_bool("RERANKER_ENABLED", defaults.enabled),
            model=os.environ.get("RERANKER_MODEL", defaults.model).strip(),
            device=os.environ.get("RERANKER_DEVICE", defaults.device).strip().lower(),
            candidate_k=_env_int("RERANKER_CANDIDATE_K", defaults.candidate_k),
            top_k=_env_int("RERANKER_TOP_K", defaults.top_k),
            batch_size=_env_int("RERANKER_BATCH_SIZE", defaults.batch_size),
            fallback_enabled=_env_bool("RERANKER_FALLBACK_ENABLED", defaults.fallback_enabled),
            max_length=_env_int("RERANKER_MAX_LENGTH", defaults.max_length),
            revision=os.environ.get("RERANKER_REVISION", "").strip() or None,
        )
