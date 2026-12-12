from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

import psycopg

from ml_worker.rag.retrieval import (
    Candidate,
    PostgresSearchStore,
    SearchFilters,
    SearchStoreError,
    Visibility,
    _candidate,
)
from ml_worker.rag.store import vector_literal


class IndexKind(StrEnum):
    PREFIX = "prefix"
    PLAIN = "plain"


class Retrieval(StrEnum):
    HYBRID = "hybrid"
    SEMANTIC = "semantic"
    LEXICAL = "lexical"
    HYBRID_TSVECTOR = "hybrid_tsvector"


@dataclass(frozen=True)
class Variant:
    key: str
    label: str
    index: IndexKind
    retrieval: Retrieval
    rerank: bool
    agent: bool


VARIANTS = (
    Variant("A", "production", IndexKind.PREFIX, Retrieval.HYBRID, True, True),
    Variant("B", "single attempt", IndexKind.PREFIX, Retrieval.HYBRID, True, False),
    Variant("C", "no reranker", IndexKind.PREFIX, Retrieval.HYBRID, False, False),
    Variant("D", "no full-text", IndexKind.PREFIX, Retrieval.SEMANTIC, True, False),
    Variant("E", "no semantic", IndexKind.PREFIX, Retrieval.LEXICAL, True, False),
    Variant("F", "no context prefix", IndexKind.PLAIN, Retrieval.HYBRID, True, False),
    Variant(
        "G",
        "tsvector full-text",
        IndexKind.PREFIX,
        Retrieval.HYBRID_TSVECTOR,
        True,
        False,
    ),
)
VARIANTS_BY_KEY = {variant.key: variant for variant in VARIANTS}

VISIBLE = """
WITH visible AS MATERIALIZED (
  SELECT doc_id FROM rag_documents
  WHERE written_at <= %(as_of)s
    AND (%(doc_types)s::text[] IS NULL OR doc_type = ANY(%(doc_types)s::text[]))
    AND (%(asset)s::text IS NULL OR asset = %(asset)s::text)
)
"""
SEMANTIC = """
, semantic AS (
  SELECT c.chunk_id, row_number() OVER (ORDER BY c.embedding <=> %(embedding)s::vector) AS rank
  FROM rag_chunks c
  WHERE c.doc_id IN (SELECT doc_id FROM visible)
  ORDER BY c.embedding <=> %(embedding)s::vector
  LIMIT %(limit)s
)
"""
BM25 = """
, lexical AS (
  SELECT c.chunk_id, row_number() OVER (ORDER BY pdb.score(c.chunk_id) DESC) AS rank
  FROM rag_chunks c
  WHERE (c.content ||| %(text)s OR c.section ||| %(text)s OR c.context_prefix ||| %(text)s)
    AND c.doc_id IN (SELECT doc_id FROM visible)
  ORDER BY pdb.score(c.chunk_id) DESC
  LIMIT %(limit)s
)
"""
TSVECTOR = """
, terms AS (
  SELECT to_tsquery('simple', coalesce(array_to_string(ARRAY(
    SELECT quote_literal(lexeme)
    FROM unnest(tsvector_to_array(to_tsvector('simple', %(text)s))) AS lexeme
  ), ' | '), '')) AS query
),
documents AS (
  SELECT c.chunk_id,
         to_tsvector('simple', concat_ws(' ', c.section, c.content, c.context_prefix)) AS words
  FROM rag_chunks c
  WHERE c.doc_id IN (SELECT doc_id FROM visible)
),
lexical AS (
  SELECT d.chunk_id,
         row_number() OVER (ORDER BY ts_rank_cd(d.words, t.query) DESC, d.chunk_id) AS rank
  FROM documents d CROSS JOIN terms t
  WHERE d.words @@ t.query
  ORDER BY ts_rank_cd(d.words, t.query) DESC, d.chunk_id
  LIMIT %(limit)s
)
"""
FUSED_TEMPLATE = """
, fused AS (
  SELECT chunk_id, sum(1.0 / (%(rrf_k)s + rank)) AS rrf
  FROM ({sources}) ranked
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
SEMANTIC_SOURCE = "SELECT chunk_id, rank FROM semantic"
LEXICAL_SOURCE = "SELECT chunk_id, rank FROM lexical"
ALL_CHUNKS = """
SELECT d.source_path, c.content
FROM rag_chunks c
JOIN rag_documents d ON d.doc_id = c.doc_id
ORDER BY d.source_path, c.ord
"""


def search_sql(retrieval: Retrieval) -> str:
    match retrieval:
        case Retrieval.SEMANTIC:
            parts, sources = [SEMANTIC], [SEMANTIC_SOURCE]
        case Retrieval.LEXICAL:
            parts, sources = [BM25], [LEXICAL_SOURCE]
        case Retrieval.HYBRID_TSVECTOR:
            parts, sources = [SEMANTIC, TSVECTOR], [SEMANTIC_SOURCE, LEXICAL_SOURCE]
        case Retrieval.HYBRID:
            parts, sources = [SEMANTIC, BM25], [SEMANTIC_SOURCE, LEXICAL_SOURCE]
    fused = FUSED_TEMPLATE.format(sources=" UNION ALL ".join(sources))
    return VISIBLE + "".join(parts) + fused


@dataclass(frozen=True)
class IndexedChunk:
    source_path: str
    content: str


class EvalSearchStore:
    def __init__(
        self,
        connection: psycopg.Connection[tuple[object, ...]],
        retrieval: Retrieval,
    ) -> None:
        self._connection = connection
        self._retrieval = retrieval
        self._production = PostgresSearchStore(connection)

    def index_version(self) -> int:
        return self._production.index_version()

    def visibility(self, as_of: datetime) -> Visibility:
        return self._production.visibility(as_of)

    def hybrid_search(
        self,
        embedding: Sequence[float],
        text: str,
        filters: SearchFilters,
        limit: int,
        rrf_k: int,
    ) -> list[Candidate]:
        if self._retrieval is Retrieval.HYBRID:
            return self._production.hybrid_search(
                embedding, text, filters, limit, rrf_k
            )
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
                rows = self._connection.execute(
                    search_sql(self._retrieval), parameters
                ).fetchall()
        except psycopg.Error as error:
            raise SearchStoreError(
                f"{self._retrieval.value} search failed: {type(error).__name__}"
            ) from error
        return [_candidate(row) for row in rows]

    def all_chunks(self) -> list[IndexedChunk]:
        try:
            rows = self._connection.execute(ALL_CHUNKS).fetchall()
        except psycopg.Error as error:
            raise SearchStoreError(
                f"chunk listing failed: {type(error).__name__}"
            ) from error
        chunks: list[IndexedChunk] = []
        for source_path, content in rows:
            if not isinstance(source_path, str) or not isinstance(content, str):
                raise SearchStoreError(
                    "rag_chunks returned a row of an unexpected shape"
                )
            chunks.append(IndexedChunk(source_path=source_path, content=content))
        return chunks
