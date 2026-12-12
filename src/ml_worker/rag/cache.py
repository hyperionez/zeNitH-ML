import hashlib
import json
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import psycopg
from psycopg.types.json import Jsonb

from ml_worker.rag.retrieval import SearchFilters, Visibility

CACHE_FORMAT_VERSION = 1

SELECT_ENTRY = """
UPDATE rag_query_cache
SET hit_count = hit_count + 1, last_hit_at = now()
WHERE cache_key = %(key)s AND index_version = %(version)s
RETURNING result
"""
UPSERT_ENTRY = """
INSERT INTO rag_query_cache (cache_key, index_version, result)
VALUES (%(key)s, %(version)s, %(result)s)
ON CONFLICT (cache_key) DO UPDATE SET
  index_version = EXCLUDED.index_version,
  result = EXCLUDED.result,
  created_at = now(),
  last_hit_at = NULL,
  hit_count = 0
"""
DELETE_STALE = "DELETE FROM rag_query_cache WHERE index_version <> %(version)s"


class QueryCacheError(RuntimeError):
    pass


@dataclass(frozen=True)
class CacheScope:
    index_version: int
    visibility: Visibility
    top_k: int
    score_threshold: float
    reranker_name: str


class QueryCache(Protocol):
    def get(self, key: bytes, index_version: int) -> Mapping[str, object] | None: ...

    def put(
        self, key: bytes, index_version: int, result: Mapping[str, object]
    ) -> None: ...


def normalize_query(query: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", query).casefold().split())


def cache_key(
    normalized_query: str, filters: SearchFilters, scope: CacheScope
) -> bytes:
    latest = scope.visibility.latest_written_at
    material = {
        "format": CACHE_FORMAT_VERSION,
        "query": normalized_query,
        "doc_types": sorted(filters.doc_types),
        "asset": filters.asset,
        "top_k": scope.top_k,
        "index_version": scope.index_version,
        "visible_documents": scope.visibility.document_count,
        "latest_written_at": None if latest is None else latest.isoformat(),
        "score_threshold": scope.score_threshold,
        "reranker": scope.reranker_name,
    }
    encoded = json.dumps(
        material, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).digest()


class PostgresQueryCache:
    def __init__(self, connection: psycopg.Connection[tuple[object, ...]]) -> None:
        self._connection = connection

    def get(self, key: bytes, index_version: int) -> Mapping[str, object] | None:
        try:
            row = self._connection.execute(
                SELECT_ENTRY, {"key": key, "version": index_version}
            ).fetchone()
        except psycopg.Error as error:
            raise QueryCacheError(
                f"cache lookup failed: {type(error).__name__}"
            ) from error
        if row is None:
            return None
        result = row[0]
        if not isinstance(result, dict):
            raise QueryCacheError(
                "rag_query_cache holds a result that is not an object"
            )
        return result

    def put(self, key: bytes, index_version: int, result: Mapping[str, object]) -> None:
        try:
            with self._connection.transaction():
                self._connection.execute(DELETE_STALE, {"version": index_version})
                self._connection.execute(
                    UPSERT_ENTRY,
                    {"key": key, "version": index_version, "result": Jsonb(result)},
                )
        except psycopg.Error as error:
            raise QueryCacheError(
                f"cache write failed: {type(error).__name__}"
            ) from error
