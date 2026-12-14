import math
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import psycopg

EMBEDDING_DIMENSION = 1024
INDEXER_LOCK_KEY = 7_204_550_190_512_005_001
CONNECT_TIMEOUT_SECONDS = 10
APPLICATION_NAME = "zenith-ml-indexer"

SELECT_DOCUMENTS = """
SELECT doc_id, source_path, content_hash, pipeline_signature
FROM rag_documents
"""
TRY_LOCK = "SELECT pg_try_advisory_lock(%s)"
BUMP_VERSION = """
UPDATE rag_index_state
SET version = version + 1, updated_at = now()
WHERE singleton
RETURNING version
"""
SELECT_VERSION = "SELECT version FROM rag_index_state WHERE singleton"
UPSERT_DOCUMENT = """
INSERT INTO rag_documents (
  doc_id, source_path, title, doc_type, asset, written_at,
  content_hash, pipeline_signature, chunk_count, index_version
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (source_path) DO UPDATE SET
  title = EXCLUDED.title,
  doc_type = EXCLUDED.doc_type,
  asset = EXCLUDED.asset,
  written_at = EXCLUDED.written_at,
  content_hash = EXCLUDED.content_hash,
  pipeline_signature = EXCLUDED.pipeline_signature,
  chunk_count = EXCLUDED.chunk_count,
  index_version = EXCLUDED.index_version,
  indexed_at = now()
RETURNING doc_id
"""
DELETE_CHUNKS = "DELETE FROM rag_chunks WHERE doc_id = %s"
INSERT_CHUNK = """
INSERT INTO rag_chunks (chunk_id, doc_id, ord, section, content, context_prefix, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
"""
DELETE_DOCUMENT = "DELETE FROM rag_documents WHERE doc_id = %s"


class IndexStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class StoredDocument:
    doc_id: uuid.UUID
    source_path: str
    content_hash: bytes
    pipeline_signature: bytes


@dataclass(frozen=True)
class ChunkRecord:
    ord: int
    section: str
    content: str
    context_prefix: str | None
    embedding: Sequence[float]


@dataclass(frozen=True)
class DocumentRecord:
    source_path: str
    title: str
    doc_type: str
    asset: str | None
    written_at: datetime
    content_hash: bytes
    pipeline_signature: bytes
    chunks: Sequence[ChunkRecord]


class IndexStore(Protocol):
    def try_lock(self) -> bool: ...

    def stored_documents(self) -> dict[str, StoredDocument]: ...

    def current_version(self) -> int: ...

    def replace_document(self, document: DocumentRecord) -> int: ...

    def delete_document(self, doc_id: uuid.UUID) -> int: ...


class PostgresIndexStore:
    def __init__(self, connection: psycopg.Connection[tuple[object, ...]]) -> None:
        self._connection = connection

    @classmethod
    def connect(cls, conninfo: str) -> "PostgresIndexStore":
        try:
            connection = psycopg.connect(
                conninfo,
                autocommit=True,
                connect_timeout=CONNECT_TIMEOUT_SECONDS,
                application_name=APPLICATION_NAME,
            )
        except psycopg.Error as error:
            raise IndexStoreError(
                f"database connection failed: {type(error).__name__}"
            ) from error
        return cls(connection)

    def close(self) -> None:
        self._connection.close()

    def try_lock(self) -> bool:
        with _database_errors("indexer lock failed"):
            row = self._connection.execute(TRY_LOCK, (INDEXER_LOCK_KEY,)).fetchone()
        return bool(row and row[0])

    def stored_documents(self) -> dict[str, StoredDocument]:
        with _database_errors("reading rag_documents failed"):
            rows = self._connection.execute(SELECT_DOCUMENTS).fetchall()
        documents: dict[str, StoredDocument] = {}
        for doc_id, source_path, content_hash, pipeline_signature in rows:
            if not (
                isinstance(doc_id, uuid.UUID)
                and isinstance(source_path, str)
                and isinstance(content_hash, bytes)
                and isinstance(pipeline_signature, bytes)
            ):
                raise IndexStoreError(
                    "rag_documents holds a row of an unexpected shape"
                )
            documents[source_path] = StoredDocument(
                doc_id=doc_id,
                source_path=source_path,
                content_hash=content_hash,
                pipeline_signature=pipeline_signature,
            )
        return documents

    def current_version(self) -> int:
        with _database_errors("reading rag_index_state failed"):
            row = self._connection.execute(SELECT_VERSION).fetchone()
        return _version(row)

    def replace_document(self, document: DocumentRecord) -> int:
        literals = [vector_literal(chunk.embedding) for chunk in document.chunks]
        with (
            _database_errors("writing the document failed"),
            self._connection.transaction(),
        ):
            version = _version(self._connection.execute(BUMP_VERSION).fetchone())
            row = self._connection.execute(
                UPSERT_DOCUMENT,
                (
                    uuid.uuid4(),
                    document.source_path,
                    document.title,
                    document.doc_type,
                    document.asset,
                    document.written_at,
                    document.content_hash,
                    document.pipeline_signature,
                    len(document.chunks),
                    version,
                ),
            ).fetchone()
            if row is None or not isinstance(row[0], uuid.UUID):
                raise IndexStoreError("rag_documents upsert returned no document id")
            doc_id = row[0]
            self._connection.execute(DELETE_CHUNKS, (doc_id,))
            with self._connection.cursor() as cursor:
                cursor.executemany(
                    INSERT_CHUNK,
                    [
                        (
                            uuid.uuid4(),
                            doc_id,
                            chunk.ord,
                            chunk.section,
                            chunk.content,
                            chunk.context_prefix,
                            literal,
                        )
                        for chunk, literal in zip(
                            document.chunks, literals, strict=True
                        )
                    ],
                )
        return version

    def delete_document(self, doc_id: uuid.UUID) -> int:
        with (
            _database_errors("removing the document failed"),
            self._connection.transaction(),
        ):
            version = _version(self._connection.execute(BUMP_VERSION).fetchone())
            self._connection.execute(DELETE_DOCUMENT, (doc_id,))
        return version


def vector_literal(values: Sequence[float]) -> str:
    if len(values) != EMBEDDING_DIMENSION:
        raise IndexStoreError(
            f"embedding has {len(values)} dimensions, expected {EMBEDDING_DIMENSION}"
        )
    if not all(math.isfinite(value) for value in values):
        raise IndexStoreError("embedding holds a value that is not finite")
    return "[" + ",".join(repr(float(value)) for value in values) + "]"


@contextmanager
def _database_errors(action: str) -> Iterator[None]:
    try:
        yield
    except psycopg.Error as error:
        raise IndexStoreError(f"{action}: {type(error).__name__}") from error


def _version(row: tuple[object, ...] | None) -> int:
    if row is None or not isinstance(row[0], int):
        raise IndexStoreError("rag_index_state is missing; run migration 0012 first")
    return row[0]
