import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ml_worker.embedding import Embedder
from ml_worker.rag.chunking import Chunk, MarkdownChunker
from ml_worker.rag.context_prefix import ContextGenerator
from ml_worker.rag.gemini import GeminiError
from ml_worker.rag.documents import (
    DocumentError,
    SourceDocument,
    discover_documents,
    load_document,
    relative_source_path,
)
from ml_worker.rag.store import (
    EMBEDDING_DIMENSION,
    ChunkRecord,
    DocumentRecord,
    IndexStore,
    StoredDocument,
)

PIPELINE_VERSION = "rag-index-v1"
EMBEDDING_SEPARATOR = "\n\n"

logger = logging.getLogger("ml_worker.rag.indexer")

EmbedderFactory = Callable[[], Embedder]


class IndexingAborted(RuntimeError):
    pass


@dataclass
class IndexReport:
    indexed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    index_version: int | None = None
    dry_run: bool = False


def pipeline_signature(
    chunker_signature: str,
    embedding_model: str,
    embedding_revision: str,
    context_signature: str,
) -> bytes:
    description = {
        "pipeline": PIPELINE_VERSION,
        "chunker": chunker_signature,
        "embedding_model": embedding_model,
        "embedding_revision": embedding_revision,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "context": context_signature,
    }
    canonical = json.dumps(description, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).digest()


def embedding_text(chunk: Chunk, context_prefix: str | None) -> str:
    if context_prefix:
        return f"{context_prefix}{EMBEDDING_SEPARATOR}{chunk.content}"
    return chunk.content


class Indexer:
    def __init__(
        self,
        knowledge_dir: Path,
        store: IndexStore,
        chunker: MarkdownChunker,
        context_generator: ContextGenerator,
        embedder_factory: EmbedderFactory,
        signature: bytes,
        max_document_bytes: int,
    ) -> None:
        self._knowledge_dir = knowledge_dir
        self._store = store
        self._chunker = chunker
        self._context_generator = context_generator
        self._embedder_factory = embedder_factory
        self._embedder: Embedder | None = None
        self._signature = signature
        self._max_document_bytes = max_document_bytes

    def run(self, allow_empty: bool = False, dry_run: bool = False) -> IndexReport:
        if not self._store.try_lock():
            raise IndexingAborted("another indexer run holds the lock")
        try:
            paths = discover_documents(self._knowledge_dir)
        except OSError as error:
            raise IndexingAborted(
                f"knowledge folder cannot be read: {type(error).__name__}"
            ) from error
        stored = self._store.stored_documents()
        if not paths and stored and not allow_empty:
            raise IndexingAborted(
                f"knowledge folder holds no documents; refusing to remove {len(stored)} "
                "indexed documents without --allow-empty"
            )
        report = IndexReport(dry_run=dry_run)
        root = self._knowledge_dir.resolve(strict=True)
        seen = {relative_source_path(root, path) for path in paths}
        for path in paths:
            self._index_path(root, path, stored, report, dry_run)
        for source_path in sorted(set(stored) - seen):
            if dry_run:
                report.removed.append(source_path)
                continue
            report.index_version = self._store.delete_document(
                stored[source_path].doc_id
            )
            report.removed.append(source_path)
            logger.info("removed %s", source_path)
        if report.index_version is None:
            report.index_version = self._store.current_version()
        return report

    def _index_path(
        self,
        root: Path,
        path: Path,
        stored: dict[str, StoredDocument],
        report: IndexReport,
        dry_run: bool,
    ) -> None:
        source_path = relative_source_path(root, path)
        try:
            document = load_document(root, path, self._max_document_bytes)
        except DocumentError as error:
            report.failed.append((error.source_path, error.reason))
            logger.warning("skipped %s: %s", error.source_path, error.reason)
            return
        except OSError as error:
            report.failed.append(
                (source_path, f"file cannot be read: {type(error).__name__}")
            )
            logger.warning("skipped %s: file cannot be read", source_path)
            return
        previous = stored.get(document.source_path)
        if (
            previous is not None
            and previous.content_hash == document.content_hash
            and previous.pipeline_signature == self._signature
        ):
            report.unchanged.append(document.source_path)
            return
        if dry_run:
            report.indexed.append(document.source_path)
            return
        try:
            record = self._build_record(document)
        except GeminiError as error:
            if error.fatal:
                raise IndexingAborted(
                    f"context prefix stopped at {document.source_path}: {error}"
                ) from error
            report.failed.append(
                (document.source_path, f"context prefix failed: {error}")
            )
            logger.warning(
                "skipped %s: context prefix failed: %s", document.source_path, error
            )
            return
        except DocumentError as error:
            report.failed.append((error.source_path, error.reason))
            logger.warning("skipped %s: %s", error.source_path, error.reason)
            return
        report.index_version = self._store.replace_document(record)
        report.indexed.append(document.source_path)
        logger.info("indexed %s (%d chunks)", document.source_path, len(record.chunks))

    def _build_record(self, document: SourceDocument) -> DocumentRecord:
        chunks = self._chunker.split(document.body)
        if not chunks:
            raise DocumentError(document.source_path, "document produced no chunks")
        document_text = f"# {document.title}\n\n{document.body}"
        prefixes = [
            self._context_generator.describe(document_text, chunk.content)
            for chunk in chunks
        ]
        vectors = self._embedder_instance().embed(
            [
                embedding_text(chunk, prefix)
                for chunk, prefix in zip(chunks, prefixes, strict=True)
            ]
        )
        return DocumentRecord(
            source_path=document.source_path,
            title=document.title,
            doc_type=document.doc_type,
            asset=document.asset,
            written_at=document.written_at,
            content_hash=document.content_hash,
            pipeline_signature=self._signature,
            chunks=[
                ChunkRecord(
                    ord=chunk.ord,
                    section=chunk.section,
                    content=chunk.content,
                    context_prefix=prefix,
                    embedding=vector,
                )
                for chunk, prefix, vector in zip(chunks, prefixes, vectors, strict=True)
            ],
        )

    def _embedder_instance(self) -> Embedder:
        if self._embedder is None:
            embedder = self._embedder_factory()
            if embedder.dimension != EMBEDDING_DIMENSION:
                raise IndexingAborted(
                    f"embedder gives {embedder.dimension} dimensions, "
                    f"the index needs {EMBEDDING_DIMENSION}"
                )
            self._embedder = embedder
        return self._embedder
