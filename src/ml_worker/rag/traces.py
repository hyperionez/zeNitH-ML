import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import psycopg
from psycopg.types.json import Jsonb

INSERT_TRACE = """
INSERT INTO rag_traces (
  trace_id, cache_key, index_version, status, cached, attempts,
  rewrite_mode, chunk_count, top_score, total_ms, stages
)
VALUES (
  %(trace_id)s, %(cache_key)s, %(index_version)s, %(status)s, %(cached)s, %(attempts)s,
  %(rewrite_mode)s, %(chunk_count)s, %(top_score)s, %(total_ms)s, %(stages)s
)
"""
DELETE_EXPIRED = (
    "DELETE FROM rag_traces WHERE created_at < now() - make_interval(days => %(days)s)"
)


class TraceStatus(StrEnum):
    OK = "ok"
    INSUFFICIENT = "insufficient"
    ERROR = "error"


class RewriteMode(StrEnum):
    LLM = "llm"
    RELAXED = "relaxed"
    NONE = "none"


class TraceStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class TraceRecord:
    cache_key: bytes
    index_version: int
    status: TraceStatus
    cached: bool
    attempts: int
    rewrite_mode: RewriteMode
    chunk_count: int
    top_score: float | None
    total_ms: int
    stages: Sequence[Mapping[str, object]]


class TraceStore(Protocol):
    def record(self, trace: TraceRecord) -> None: ...


class PostgresTraceStore:
    def __init__(
        self,
        connection: psycopg.Connection[tuple[object, ...]],
        retention_days: int,
    ) -> None:
        self._connection = connection
        self._retention_days = retention_days

    def record(self, trace: TraceRecord) -> None:
        try:
            with self._connection.transaction():
                self._connection.execute(
                    INSERT_TRACE,
                    {
                        "trace_id": uuid.uuid4(),
                        "cache_key": trace.cache_key,
                        "index_version": trace.index_version,
                        "status": trace.status.value,
                        "cached": trace.cached,
                        "attempts": trace.attempts,
                        "rewrite_mode": trace.rewrite_mode.value,
                        "chunk_count": trace.chunk_count,
                        "top_score": trace.top_score,
                        "total_ms": trace.total_ms,
                        "stages": Jsonb([dict(stage) for stage in trace.stages]),
                    },
                )
                self._connection.execute(DELETE_EXPIRED, {"days": self._retention_days})
        except psycopg.Error as error:
            raise TraceStoreError(
                f"trace write failed: {type(error).__name__}"
            ) from error
