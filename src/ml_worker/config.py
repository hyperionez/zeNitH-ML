import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlsplit

from ml_worker.rag.privacy import BillingTier, DatabaseClass

ChoiceT = TypeVar("ChoiceT", bound=StrEnum)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_MODEL_NAME = "BAAI/bge-m3"
DEFAULT_MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_SEQUENCE_TOKENS = 1024
DEFAULT_MAX_TEXTS_PER_REQUEST = 64
DEFAULT_MAX_CHARACTERS_PER_TEXT = 8000
DEFAULT_MAX_BODY_BYTES = 4 * 1024 * 1024
MAX_PORT = 65535

DEFAULT_KNOWLEDGE_DIR = "/knowledge"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_CONTEXT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_CHUNK_CHARACTERS = 1600
DEFAULT_CHUNK_OVERLAP = 200
MAX_CHUNK_CHARACTERS = 4000
DEFAULT_MAX_DOCUMENT_BYTES = 400_000
DEFAULT_LLM_REQUESTS_PER_MINUTE = 10
DEFAULT_LLM_MAX_RETRIES = 2
DEFAULT_RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
DEFAULT_RERANKER_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
DEFAULT_RERANK_MAX_TOKENS = 512
DEFAULT_RERANK_BATCH_SIZE = 8
DEFAULT_CANDIDATE_COUNT = 20
DEFAULT_WIDENED_CANDIDATE_COUNT = 40
MAX_CANDIDATE_COUNT = 100
DEFAULT_SCORE_THRESHOLD = 0.3
DEFAULT_RRF_K = 60
DEFAULT_REWRITE_MAX_RETRIES = 1
DEFAULT_TRACE_RETENTION_DAYS = 90
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MODEL_NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9.\-]{0,63}")


class ConfigurationError(ValueError):
    pass


@dataclass(frozen=True)
class WorkerSettings:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    model_name: str = DEFAULT_MODEL_NAME
    model_revision: str = DEFAULT_MODEL_REVISION
    batch_size: int = DEFAULT_BATCH_SIZE
    max_sequence_tokens: int = DEFAULT_MAX_SEQUENCE_TOKENS
    max_texts_per_request: int = DEFAULT_MAX_TEXTS_PER_REQUEST
    max_characters_per_text: int = DEFAULT_MAX_CHARACTERS_PER_TEXT
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ConfigurationError("ML_WORKER_HOST must not be empty")
        if not 1 <= self.port <= MAX_PORT:
            raise ConfigurationError(f"ML_WORKER_PORT must be between 1 and {MAX_PORT}")
        if not self.model_name.strip():
            raise ConfigurationError("ML_WORKER_MODEL_NAME must not be empty")
        if not self.model_revision.strip():
            raise ConfigurationError("ML_WORKER_MODEL_REVISION must not be empty")
        for name, value in (
            ("ML_WORKER_BATCH_SIZE", self.batch_size),
            ("ML_WORKER_MAX_SEQUENCE_TOKENS", self.max_sequence_tokens),
            ("ML_WORKER_MAX_TEXTS", self.max_texts_per_request),
            ("ML_WORKER_MAX_CHARACTERS", self.max_characters_per_text),
            ("ML_WORKER_MAX_BODY_BYTES", self.max_body_bytes),
        ):
            if value < 1:
                raise ConfigurationError(f"{name} must be a positive integer")

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str] | None = None
    ) -> "WorkerSettings":
        source = os.environ if environment is None else environment
        return cls(
            host=source.get("ML_WORKER_HOST", DEFAULT_HOST).strip(),
            port=_read_integer(source, "ML_WORKER_PORT", DEFAULT_PORT),
            model_name=source.get("ML_WORKER_MODEL_NAME", DEFAULT_MODEL_NAME).strip(),
            model_revision=source.get(
                "ML_WORKER_MODEL_REVISION", DEFAULT_MODEL_REVISION
            ).strip(),
            max_body_bytes=_read_integer(
                source, "ML_WORKER_MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES
            ),
            batch_size=_read_integer(
                source, "ML_WORKER_BATCH_SIZE", DEFAULT_BATCH_SIZE
            ),
            max_sequence_tokens=_read_integer(
                source, "ML_WORKER_MAX_SEQUENCE_TOKENS", DEFAULT_MAX_SEQUENCE_TOKENS
            ),
            max_texts_per_request=_read_integer(
                source, "ML_WORKER_MAX_TEXTS", DEFAULT_MAX_TEXTS_PER_REQUEST
            ),
            max_characters_per_text=_read_integer(
                source, "ML_WORKER_MAX_CHARACTERS", DEFAULT_MAX_CHARACTERS_PER_TEXT
            ),
        )


@dataclass(frozen=True)
class IndexingSettings:
    knowledge_dir: Path = Path(DEFAULT_KNOWLEDGE_DIR)
    database_url: str = field(default="", repr=False)
    gemini_api_key: str = field(default="", repr=False)
    gemini_base_url: str = DEFAULT_GEMINI_BASE_URL
    context_model: str = DEFAULT_CONTEXT_MODEL
    billing_tier: BillingTier = BillingTier.FREE
    database_class: DatabaseClass = DatabaseClass.REAL
    allow_free_tier_on_real: bool = False
    chunk_characters: int = DEFAULT_CHUNK_CHARACTERS
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    max_document_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES
    llm_requests_per_minute: int = DEFAULT_LLM_REQUESTS_PER_MINUTE
    llm_max_retries: int = DEFAULT_LLM_MAX_RETRIES

    def __post_init__(self) -> None:
        _require_flag(self.allow_free_tier_on_real)
        if not str(self.knowledge_dir).strip():
            raise ConfigurationError("RAG_KNOWLEDGE_DIR must not be empty")
        if not MODEL_NAME_PATTERN.fullmatch(self.context_model):
            raise ConfigurationError("RAG_CONTEXT_MODEL is not a valid model name")
        _validate_base_url(self.gemini_base_url)
        for name, value in (
            ("RAG_CHUNK_CHARACTERS", self.chunk_characters),
            ("RAG_MAX_DOCUMENT_BYTES", self.max_document_bytes),
            ("RAG_LLM_REQUESTS_PER_MINUTE", self.llm_requests_per_minute),
        ):
            if value < 1:
                raise ConfigurationError(f"{name} must be a positive integer")
        if self.chunk_characters > MAX_CHUNK_CHARACTERS:
            raise ConfigurationError(
                f"RAG_CHUNK_CHARACTERS must be at most {MAX_CHUNK_CHARACTERS}"
            )
        if not 0 <= self.chunk_overlap < self.chunk_characters:
            raise ConfigurationError(
                "RAG_CHUNK_OVERLAP must be at least 0 and below RAG_CHUNK_CHARACTERS"
            )
        if self.llm_max_retries < 0:
            raise ConfigurationError("RAG_LLM_MAX_RETRIES must not be negative")

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str] | None = None
    ) -> "IndexingSettings":
        source = os.environ if environment is None else environment
        return cls(
            knowledge_dir=Path(
                _read_text(source, "RAG_KNOWLEDGE_DIR", DEFAULT_KNOWLEDGE_DIR)
            ),
            database_url=source.get("ML_DATABASE_URL", "").strip(),
            gemini_api_key=source.get("GEMINI_API_KEY", "").strip(),
            gemini_base_url=_read_text(
                source, "GEMINI_BASE_URL", DEFAULT_GEMINI_BASE_URL
            ),
            context_model=_read_text(
                source, "RAG_CONTEXT_MODEL", DEFAULT_CONTEXT_MODEL
            ),
            billing_tier=_read_choice(
                source, "RAG_LLM_BILLING_TIER", BillingTier, BillingTier.FREE
            ),
            database_class=_read_choice(
                source, "RAG_DATABASE_CLASS", DatabaseClass, DatabaseClass.REAL
            ),
            allow_free_tier_on_real=_read_boolean(
                source, "RAG_ALLOW_FREE_TIER_ON_REAL", False
            ),
            chunk_characters=_read_integer(
                source, "RAG_CHUNK_CHARACTERS", DEFAULT_CHUNK_CHARACTERS
            ),
            chunk_overlap=_read_integer(
                source, "RAG_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP
            ),
            max_document_bytes=_read_integer(
                source, "RAG_MAX_DOCUMENT_BYTES", DEFAULT_MAX_DOCUMENT_BYTES
            ),
            llm_requests_per_minute=_read_integer(
                source, "RAG_LLM_REQUESTS_PER_MINUTE", DEFAULT_LLM_REQUESTS_PER_MINUTE
            ),
            llm_max_retries=_read_integer(
                source, "RAG_LLM_MAX_RETRIES", DEFAULT_LLM_MAX_RETRIES
            ),
        )


@dataclass(frozen=True)
class QuerySettings:
    database_url: str = field(default="", repr=False)
    gemini_api_key: str = field(default="", repr=False)
    gemini_base_url: str = DEFAULT_GEMINI_BASE_URL
    rewrite_model: str = DEFAULT_CONTEXT_MODEL
    billing_tier: BillingTier = BillingTier.FREE
    database_class: DatabaseClass = DatabaseClass.REAL
    allow_free_tier_on_real: bool = False
    reranker_name: str = DEFAULT_RERANKER_NAME
    reranker_revision: str = DEFAULT_RERANKER_REVISION
    rerank_max_tokens: int = DEFAULT_RERANK_MAX_TOKENS
    rerank_batch_size: int = DEFAULT_RERANK_BATCH_SIZE
    candidate_count: int = DEFAULT_CANDIDATE_COUNT
    widened_candidate_count: int = DEFAULT_WIDENED_CANDIDATE_COUNT
    score_threshold: float = DEFAULT_SCORE_THRESHOLD
    rrf_k: int = DEFAULT_RRF_K
    llm_requests_per_minute: int = DEFAULT_LLM_REQUESTS_PER_MINUTE
    llm_max_retries: int = DEFAULT_REWRITE_MAX_RETRIES
    trace_retention_days: int = DEFAULT_TRACE_RETENTION_DAYS

    def __post_init__(self) -> None:
        _require_flag(self.allow_free_tier_on_real)
        if not MODEL_NAME_PATTERN.fullmatch(self.rewrite_model):
            raise ConfigurationError("RAG_REWRITE_MODEL is not a valid model name")
        _validate_base_url(self.gemini_base_url)
        if not self.reranker_name.strip():
            raise ConfigurationError("RAG_RERANKER_MODEL must not be empty")
        if not self.reranker_revision.strip():
            raise ConfigurationError("RAG_RERANKER_REVISION must not be empty")
        for name, value in (
            ("RAG_RERANK_MAX_TOKENS", self.rerank_max_tokens),
            ("RAG_RERANK_BATCH_SIZE", self.rerank_batch_size),
            ("RAG_CANDIDATES", self.candidate_count),
            ("RAG_WIDENED_CANDIDATES", self.widened_candidate_count),
            ("RAG_RRF_K", self.rrf_k),
            ("RAG_LLM_REQUESTS_PER_MINUTE", self.llm_requests_per_minute),
            ("RAG_TRACE_RETENTION_DAYS", self.trace_retention_days),
        ):
            if value < 1:
                raise ConfigurationError(f"{name} must be a positive integer")
        if self.widened_candidate_count > MAX_CANDIDATE_COUNT:
            raise ConfigurationError(
                f"RAG_WIDENED_CANDIDATES must be at most {MAX_CANDIDATE_COUNT}"
            )
        if self.candidate_count > self.widened_candidate_count:
            raise ConfigurationError(
                "RAG_CANDIDATES must not exceed RAG_WIDENED_CANDIDATES"
            )
        if not 0.0 < self.score_threshold < 1.0:
            raise ConfigurationError("RAG_SCORE_THRESHOLD must be between 0 and 1")
        if self.llm_max_retries < 0:
            raise ConfigurationError("RAG_REWRITE_MAX_RETRIES must not be negative")

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str] | None = None
    ) -> "QuerySettings":
        source = os.environ if environment is None else environment
        return cls(
            database_url=source.get("ML_DATABASE_URL", "").strip(),
            gemini_api_key=source.get("GEMINI_API_KEY", "").strip(),
            gemini_base_url=_read_text(
                source, "GEMINI_BASE_URL", DEFAULT_GEMINI_BASE_URL
            ),
            rewrite_model=_read_text(
                source, "RAG_REWRITE_MODEL", DEFAULT_CONTEXT_MODEL
            ),
            billing_tier=_read_choice(
                source, "RAG_LLM_BILLING_TIER", BillingTier, BillingTier.FREE
            ),
            database_class=_read_choice(
                source, "RAG_DATABASE_CLASS", DatabaseClass, DatabaseClass.REAL
            ),
            allow_free_tier_on_real=_read_boolean(
                source, "RAG_ALLOW_FREE_TIER_ON_REAL", False
            ),
            reranker_name=_read_text(
                source, "RAG_RERANKER_MODEL", DEFAULT_RERANKER_NAME
            ),
            reranker_revision=_read_text(
                source, "RAG_RERANKER_REVISION", DEFAULT_RERANKER_REVISION
            ),
            rerank_max_tokens=_read_integer(
                source, "RAG_RERANK_MAX_TOKENS", DEFAULT_RERANK_MAX_TOKENS
            ),
            rerank_batch_size=_read_integer(
                source, "RAG_RERANK_BATCH_SIZE", DEFAULT_RERANK_BATCH_SIZE
            ),
            candidate_count=_read_integer(
                source, "RAG_CANDIDATES", DEFAULT_CANDIDATE_COUNT
            ),
            widened_candidate_count=_read_integer(
                source, "RAG_WIDENED_CANDIDATES", DEFAULT_WIDENED_CANDIDATE_COUNT
            ),
            score_threshold=_read_float(
                source, "RAG_SCORE_THRESHOLD", DEFAULT_SCORE_THRESHOLD
            ),
            rrf_k=_read_integer(source, "RAG_RRF_K", DEFAULT_RRF_K),
            llm_requests_per_minute=_read_integer(
                source, "RAG_LLM_REQUESTS_PER_MINUTE", DEFAULT_LLM_REQUESTS_PER_MINUTE
            ),
            llm_max_retries=_read_integer(
                source, "RAG_REWRITE_MAX_RETRIES", DEFAULT_REWRITE_MAX_RETRIES
            ),
            trace_retention_days=_read_integer(
                source, "RAG_TRACE_RETENTION_DAYS", DEFAULT_TRACE_RETENTION_DAYS
            ),
        )


def _validate_base_url(base_url: str) -> None:
    try:
        parts = urlsplit(base_url)
        host = parts.hostname
        port = parts.port
    except ValueError as error:
        raise ConfigurationError("GEMINI_BASE_URL cannot be parsed") from error
    if host is None:
        raise ConfigurationError("GEMINI_BASE_URL must name a host")
    if port == 0:
        raise ConfigurationError("GEMINI_BASE_URL port must be between 1 and 65535")
    if parts.username is not None or parts.password is not None:
        raise ConfigurationError("GEMINI_BASE_URL must not hold credentials")
    if "?" in base_url or "#" in base_url:
        raise ConfigurationError("GEMINI_BASE_URL must not hold a query")
    secure = parts.scheme == "https" or (
        parts.scheme == "http" and host in LOOPBACK_HOSTS
    )
    if not secure:
        raise ConfigurationError("GEMINI_BASE_URL must use https")


def _read_text(source: Mapping[str, str], name: str, default: str) -> str:
    raw = source.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def _read_choice(
    source: Mapping[str, str], name: str, choices: type[ChoiceT], default: ChoiceT
) -> ChoiceT:
    raw = source.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return choices(raw.strip().lower())
    except ValueError as error:
        allowed = ", ".join(member.value for member in choices)
        raise ConfigurationError(f"{name} must be one of: {allowed}") from error


def _read_boolean(source: Mapping[str, str], name: str, default: bool) -> bool:
    raw = source.get(name)
    if raw is None or raw == "":
        return default
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise ConfigurationError(f"{name} must be true or false")


def _require_flag(value: object) -> None:
    if not isinstance(value, bool):
        raise ConfigurationError("RAG_ALLOW_FREE_TIER_ON_REAL must be true or false")


def _read_integer(source: Mapping[str, str], name: str, default: int) -> int:
    raw = source.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip(), 10)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be an integer") from error


def _read_float(source: Mapping[str, str], name: str, default: float) -> float:
    raw = source.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a number") from error
    if not math.isfinite(value):
        raise ConfigurationError(f"{name} must be a finite number")
    return value
