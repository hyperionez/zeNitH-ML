import logging
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import uvicorn

from ml_worker.app import create_app
from ml_worker.config import QuerySettings, WorkerSettings
from ml_worker.embedding import Embedder, SentenceTransformerEmbedder
from ml_worker.rag.agent import QueryStores, SearchService
from ml_worker.rag.cache import PostgresQueryCache
from ml_worker.rag.gemini import GeminiError, create_http_client
from ml_worker.rag.privacy import (
    FREE_TIER_ON_REAL_OPT_IN_WARNING,
    free_tier_on_real_opted_in,
    llm_privacy_block_reason,
)
from ml_worker.rag.reranker import CrossEncoderReranker
from ml_worker.rag.retrieval import PostgresSearchStore, connect
from ml_worker.rag.rewrite import (
    USER_AGENT,
    GeminiQueryRewriter,
    QueryRewriter,
    RelaxingRewriter,
)
from ml_worker.rag.traces import PostgresTraceStore

logger = logging.getLogger("ml_worker")


def main() -> None:
    settings = WorkerSettings.from_environment()
    query_settings = QuerySettings.from_environment()
    with ExitStack() as resources:
        rewriter = _rewriter(query_settings, resources)

        def search_service_factory(embedder: Embedder) -> SearchService:
            return SearchService(
                settings=query_settings,
                embedder=embedder,
                reranker=CrossEncoderReranker.from_settings(query_settings),
                rewriter=rewriter,
                stores_factory=lambda: _stores(query_settings),
            )

        application = create_app(
            settings,
            SentenceTransformerEmbedder.from_settings,
            search_service_factory,
        )
        uvicorn.run(
            application, host=settings.host, port=settings.port, log_level="info"
        )


@contextmanager
def _stores(settings: QuerySettings) -> Iterator[QueryStores]:
    connection = connect(settings.database_url)
    try:
        yield QueryStores(
            search=PostgresSearchStore(connection),
            cache=PostgresQueryCache(connection),
            traces=PostgresTraceStore(connection, settings.trace_retention_days),
        )
    finally:
        connection.close()


def _rewriter(settings: QuerySettings, resources: ExitStack) -> QueryRewriter:
    reason = llm_privacy_block_reason(
        settings.database_class,
        settings.billing_tier,
        allow_free_tier_on_real=settings.allow_free_tier_on_real,
    )
    if reason is not None:
        logger.warning("query rewrite uses relaxed filters: %s", reason)
        return RelaxingRewriter()
    if not settings.gemini_api_key.strip():
        logger.warning("query rewrite uses relaxed filters: GEMINI_API_KEY is not set")
        return RelaxingRewriter()
    if free_tier_on_real_opted_in(
        settings.database_class,
        settings.billing_tier,
        allow_free_tier_on_real=settings.allow_free_tier_on_real,
    ):
        logger.warning(FREE_TIER_ON_REAL_OPT_IN_WARNING)
    client = resources.enter_context(create_http_client(USER_AGENT))
    try:
        return GeminiQueryRewriter.from_settings(settings, client)
    except GeminiError as error:
        logger.warning("query rewrite uses relaxed filters: %s", error.detail)
        return RelaxingRewriter()


if __name__ == "__main__":
    main()
