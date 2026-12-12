import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from ml_worker.config import (
    DEFAULT_CONTEXT_MODEL,
    MODEL_NAME_PATTERN,
    ConfigurationError,
)
from rag_eval.variants import IndexKind

DEFAULT_JUDGE_MODEL = "gemini-3.5-flash"
DEFAULT_ANSWER_REQUESTS_PER_MINUTE = 4


@dataclass(frozen=True)
class EvalSettings:
    prefix_database_url: str = field(default="", repr=False)
    plain_database_url: str = field(default="", repr=False)
    answer_model: str = DEFAULT_CONTEXT_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL
    answer_requests_per_minute: int = DEFAULT_ANSWER_REQUESTS_PER_MINUTE

    def __post_init__(self) -> None:
        for name, model in (
            ("RAG_EVAL_ANSWER_MODEL", self.answer_model),
            ("RAG_EVAL_JUDGE_MODEL", self.judge_model),
        ):
            if not MODEL_NAME_PATTERN.fullmatch(model):
                raise ConfigurationError(f"{name} is not a valid model name")
        if self.answer_requests_per_minute < 1:
            raise ConfigurationError(
                "RAG_EVAL_REQUESTS_PER_MINUTE must be a positive integer"
            )

    def database_url(self, index: IndexKind) -> str:
        prefix = index is IndexKind.PREFIX
        url = self.prefix_database_url if prefix else self.plain_database_url
        if not url:
            variable = "RAG_EVAL_PREFIX_URL" if prefix else "RAG_EVAL_PLAIN_URL"
            raise ConfigurationError(f"{variable} is not set")
        return url

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str] | None = None
    ) -> "EvalSettings":
        source = os.environ if environment is None else environment
        raw_rate = source.get("RAG_EVAL_REQUESTS_PER_MINUTE", "").strip()
        try:
            rate = int(raw_rate, 10) if raw_rate else DEFAULT_ANSWER_REQUESTS_PER_MINUTE
        except ValueError as error:
            raise ConfigurationError(
                "RAG_EVAL_REQUESTS_PER_MINUTE must be an integer"
            ) from error
        return cls(
            prefix_database_url=source.get("RAG_EVAL_PREFIX_URL", "").strip(),
            plain_database_url=source.get("RAG_EVAL_PLAIN_URL", "").strip(),
            answer_model=source.get("RAG_EVAL_ANSWER_MODEL", "").strip()
            or DEFAULT_CONTEXT_MODEL,
            judge_model=source.get("RAG_EVAL_JUDGE_MODEL", "").strip()
            or DEFAULT_JUDGE_MODEL,
            answer_requests_per_minute=rate,
        )
