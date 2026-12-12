import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import psycopg

from ml_worker.rag.store import vector_literal

CONNECT_TIMEOUT_SECONDS = 5
STATEMENT_TIMEOUT_MILLISECONDS = 10_000
APPLICATION_NAME = "zenith-ml-query"

SELECT_INDEX_VERSION = "SELECT version FROM rag_index_state WHERE singleton"
SELECT_VISIBILITY = """
SELECT count(*), max(written_at)
FROM rag_documents
WHERE written_at <= %(as_of)s
"""
HYBRID_SEARCH = """
WITH visible AS MATERIALIZED (
  SELECT doc_id FROM rag_documents
  WHERE written_at <= %(as_of)s
    AND (%(doc_types)s::text[] IS NULL OR doc_type = ANY(%(doc_types)s::text[]))
    AND (%(asset)s::text IS NULL OR asset = %(asset)s::text)
),
semantic AS (
  SELECT c.chunk_id, row_number() OVER (ORDER BY c.embedding <=> %(embedding)s::vector) AS rank
  FROM rag_chunks c
  WHERE c.doc_id IN (SELECT doc_id FROM visible)
  ORDER BY c.embedding <=> %(embedding)s::vector
  LIMIT %(limit)s
),
lexical AS (
  SELECT c.chunk_id, row_number() OVER (ORDER BY pdb.score(c.chunk_id) DESC) AS rank
  FROM rag_chunks c
  WHERE (c.content ||| %(text)s OR c.section ||| %(text)s OR c.context_prefix ||| %(text)s)
    AND c.doc_id IN (SELECT doc_id FROM visible)
  ORDER BY pdb.score(c.chunk_id) DESC
  LIMIT %(limit)s
),
fused AS (
  SELECT chunk_id, sum(1.0 / (%(rrf_k)s + rank)) AS rrf
  FROM (SELECT chunk_id, rank FROM semantic UNION ALL SELECT chunk_id, rank FROM lexical) ranked
  GROUP BY chunk_id
)
SELECT c.chunk_id, c.doc_id, d.title, d.source_path, d.doc_type, d.asset, d.written_at,
       c.section, c.content, c.context_prefix, f.rrf::float8
FROM fused f
JOIN rag_chunks c ON c.chunk_id = f.chunk_id
JOIN rag_documents d ON d.doc_id = c.doc_id
ORDER BY f.rrf DESC, c.chunk_id
LIMIT %(limit)s
"""


class SearchStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class SearchFilters:
    as_of: datetime
    doc_types: tuple[str, ...] = ()
    asset: str | None = None

    def relaxed(self) -> "SearchFilters":
        return SearchFilters(as_of=self.as_of)


@dataclass(frozen=True)
class Visibility:
    document_count: int
    latest_written_at: datetime | None


@dataclass(frozen=True)
class Candidate:
    chunk_id: uuid.UUID
    doc_id: uuid.UUID
    title: str
    source_path: str
    doc_type: str
    asset: str | None
    written_at: datetime
    section: str
    content: str
    context_prefix: str | None
    fusion_score: float

    def rerank_text(self) -> str:
        lines = [self.title]
        if self.section:
            lines.append(self.section)
        if self.context_prefix:
            lines.append(self.context_prefix)
        lines.append(self.content)
        return "\n".join(lines)


class SearchStore(Protocol):
    def index_version(self) -> int: ...

    def visibility(self, as_of: datetime) -> Visibility: ...

    def hybrid_search(
        self,
        embedding: Sequence[float],
        text: str,
        filters: SearchFilters,
        limit: int,
        rrf_k: int,
    ) -> list[Candidate]: ...


def connect(conninfo: str) -> psycopg.Connection[tuple[object, ...]]:
    try:
        return psycopg.connect(
            conninfo,
            autocommit=True,
            connect_timeout=CONNECT_TIMEOUT_SECONDS,
            application_name=APPLICATION_NAME,
            options=f"-c statement_timeout={STATEMENT_TIMEOUT_MILLISECONDS}",
        )
    except psycopg.Error as error:
        raise SearchStoreError(
            f"database connection failed: {type(error).__name__}"
        ) from error


class PostgresSearchStore:
    def __init__(self, connection: psycopg.Connection[tuple[object, ...]]) -> None:
        self._connection = connection

    def index_version(self) -> int:
        row = self._execute_one(SELECT_INDEX_VERSION, {})
        if row is None or not isinstance(row[0], int):
            raise SearchStoreError("rag_index_state is missing; run migration 0012")
        return row[0]

    def visibility(self, as_of: datetime) -> Visibility:
        row = self._execute_one(SELECT_VISIBILITY, {"as_of": as_of})
        if row is None or not isinstance(row[0], int):
            raise SearchStoreError("rag_documents returned no visibility row")
        latest_written = row[1]
        if not (latest_written is None or isinstance(latest_written, datetime)):
            raise SearchStoreError("rag_documents returned an unexpected written_at")
        return Visibility(document_count=row[0], latest_written_at=latest_written)

    def hybrid_search(
        self,
        embedding: Sequence[float],
        text: str,
        filters: SearchFilters,
        limit: int,
        rrf_k: int,
    ) -> list[Candidate]:
        parameters = {
            "as_of": filters.as_of,
            "doc_types": list(filters.doc_types) or None,
            "asset": filters.asset,
            "embedding": vector_literal(embedding),
            "text": text,
            "limit": limit,
            "rrf_k": rrf_k,
        }
        try:
            with self._connection.transaction():
                self._connection.execute("SET LOCAL paradedb.planner_warnings = off")
                self._connection.execute(
                    "SET LOCAL hnsw.iterative_scan = relaxed_order"
                )
                rows = self._connection.execute(HYBRID_SEARCH, parameters).fetchall()
        except psycopg.Error as error:
            raise SearchStoreError(
                f"hybrid search failed: {type(error).__name__}"
            ) from error
        return [_candidate(row) for row in rows]

    def _execute_one(
        self, query: str, parameters: dict[str, object]
    ) -> tuple[object, ...] | None:
        try:
            return self._connection.execute(query, parameters).fetchone()
        except psycopg.Error as error:
            raise SearchStoreError(
                f"database query failed: {type(error).__name__}"
            ) from error


def _candidate(row: tuple[object, ...]) -> Candidate:
    (
        chunk_id,
        doc_id,
        title,
        source_path,
        doc_type,
        asset,
        written_at,
        section,
        content,
        context_prefix,
        fusion_score,
    ) = row
    if not (
        isinstance(chunk_id, uuid.UUID)
        and isinstance(doc_id, uuid.UUID)
        and isinstance(title, str)
        and isinstance(source_path, str)
        and isinstance(doc_type, str)
        and (asset is None or isinstance(asset, str))
        and isinstance(written_at, datetime)
        and isinstance(section, str)
        and isinstance(content, str)
        and (context_prefix is None or isinstance(context_prefix, str))
        and isinstance(fusion_score, float)
    ):
        raise SearchStoreError("hybrid search returned a row of an unexpected shape")
    return Candidate(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=title,
        source_path=source_path,
        doc_type=doc_type,
        asset=asset,
        written_at=written_at,
        section=section,
        content=content,
        context_prefix=context_prefix,
        fusion_score=fusion_score,
    )
