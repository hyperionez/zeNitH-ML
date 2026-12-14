import argparse
import logging
import sys
from collections.abc import Sequence
from contextlib import ExitStack

from ml_worker.config import ConfigurationError, IndexingSettings, WorkerSettings
from ml_worker.embedding import Embedder, EmbeddingError, SentenceTransformerEmbedder
from ml_worker.rag.chunking import MarkdownChunker
from ml_worker.rag.context_prefix import (
    USER_AGENT,
    ContextGenerator,
    GeminiContextGenerator,
    NoContextGenerator,
)
from ml_worker.rag.gemini import GeminiError, create_http_client
from ml_worker.rag.indexer import (
    IndexingAborted,
    IndexReport,
    Indexer,
    pipeline_signature,
)
from ml_worker.rag.privacy import (
    FREE_TIER_ON_REAL_OPT_IN_WARNING,
    free_tier_on_real_opted_in,
    llm_privacy_block_reason,
)
from ml_worker.rag.store import IndexStoreError, PostgresIndexStore

EXIT_OK = 0
EXIT_DOCUMENTS_FAILED = 1
EXIT_ABORTED = 2

logger = logging.getLogger("ml_worker.rag")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    try:
        worker_settings = WorkerSettings.from_environment()
        settings = IndexingSettings.from_environment()
    except ConfigurationError as error:
        logger.error("configuration: %s", error)
        return EXIT_ABORTED
    with ExitStack() as resources:
        try:
            store = PostgresIndexStore.connect(settings.database_url)
        except IndexStoreError as error:
            logger.error("%s", error)
            return EXIT_ABORTED
        resources.callback(store.close)
        context_generator = _context_generator(settings, resources)
        chunker = MarkdownChunker(settings.chunk_characters, settings.chunk_overlap)

        def embedder_factory() -> Embedder:
            return SentenceTransformerEmbedder.from_settings(worker_settings)

        indexer = Indexer(
            knowledge_dir=settings.knowledge_dir,
            store=store,
            chunker=chunker,
            context_generator=context_generator,
            embedder_factory=embedder_factory,
            signature=pipeline_signature(
                chunker.signature,
                worker_settings.model_name,
                worker_settings.model_revision,
                context_generator.signature,
            ),
            max_document_bytes=settings.max_document_bytes,
        )
        try:
            report = indexer.run(
                allow_empty=arguments.allow_empty, dry_run=arguments.dry_run
            )
        except (IndexingAborted, IndexStoreError, EmbeddingError) as error:
            logger.error("indexing stopped: %s", error)
            return EXIT_ABORTED
    _print_report(report)
    return EXIT_DOCUMENTS_FAILED if report.failed else EXIT_OK


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ml-worker-index",
        description="Index the knowledge folder into rag_documents and rag_chunks.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list what would be indexed or removed without calling Gemini or writing",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="allow removing every indexed document when the knowledge folder is empty",
    )
    return parser.parse_args(argv)


def _context_generator(
    settings: IndexingSettings, resources: ExitStack
) -> ContextGenerator:
    reason = llm_privacy_block_reason(
        settings.database_class,
        settings.billing_tier,
        allow_free_tier_on_real=settings.allow_free_tier_on_real,
    )
    if reason is not None:
        logger.warning("context prefix off: %s", reason)
        return NoContextGenerator()
    if not settings.gemini_api_key.strip():
        logger.warning("context prefix off: GEMINI_API_KEY is not set")
        return NoContextGenerator()
    if free_tier_on_real_opted_in(
        settings.database_class,
        settings.billing_tier,
        allow_free_tier_on_real=settings.allow_free_tier_on_real,
    ):
        logger.warning(FREE_TIER_ON_REAL_OPT_IN_WARNING)
    client = resources.enter_context(create_http_client(USER_AGENT))
    try:
        return GeminiContextGenerator.from_settings(settings, client)
    except GeminiError as error:
        logger.warning("context prefix off: %s", error.detail)
        return NoContextGenerator()


def _print_report(report: IndexReport) -> None:
    verb = "would index" if report.dry_run else "indexed"
    removal = "would remove" if report.dry_run else "removed"
    print(f"{verb}: {len(report.indexed)}")
    for source_path in report.indexed:
        print(f"  + {source_path}")
    print(f"unchanged: {len(report.unchanged)}")
    print(f"{removal}: {len(report.removed)}")
    for source_path in report.removed:
        print(f"  - {source_path}")
    print(f"failed: {len(report.failed)}")
    for source_path, reason in report.failed:
        print(f"  ! {source_path}: {reason}")
    print(f"index version: {report.index_version}")


if __name__ == "__main__":
    sys.exit(main())
