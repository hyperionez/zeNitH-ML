import logging
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from ml_worker.config import WorkerSettings
from ml_worker.embedding import Embedder, EmbeddingError
from ml_worker.rag.agent import (
    ResultChunk,
    SearchOutcome,
    SearchRequest,
    SearchService,
    SearchStatus,
)
from ml_worker.rag.documents import MAX_ASSET_CHARACTERS
from ml_worker.rag.reranker import RerankError
from ml_worker.rag.retrieval import SearchFilters, SearchStoreError

EmbedderFactory = Callable[[WorkerSettings], Embedder]
SearchServiceFactory = Callable[[Embedder], SearchService]

MAX_QUERY_CHARACTERS = 500
MAX_TOP_K = 10
DEFAULT_TOP_K = 5

DocumentType = Literal["thesis", "journal", "philosophy", "research", "ai_analysis"]

logger = logging.getLogger("ml_worker.app")


class HealthResponse(BaseModel):
    status: str
    model: str
    dimension: int
    rag_search: bool


class EmbedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texts: list[str]


class EmbedResponse(BaseModel):
    model: str
    dimension: int
    embeddings: list[list[float]]


class RagSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARACTERS)
    as_of: AwareDatetime
    doc_types: list[DocumentType] = Field(default_factory=list, max_length=5)
    asset: str | None = Field(
        default=None, min_length=1, max_length=MAX_ASSET_CHARACTERS
    )
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)

    @field_validator("query")
    @classmethod
    def _query_has_text(cls, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError("query must hold text")
        return value.strip()

    @field_validator("asset")
    @classmethod
    def _asset_is_symbol(cls, value: str | None) -> str | None:
        if value is None:
            return None
        symbol = value.strip().upper()
        if not symbol or any(character.isspace() for character in symbol):
            raise ValueError("asset must be one symbol")
        return symbol


class RagChunk(BaseModel):
    chunk_id: uuid.UUID
    doc_id: uuid.UUID
    title: str
    source_path: str
    doc_type: str
    asset: str | None
    written_at: datetime
    section: str
    content: str
    score: float


class RagSuggestion(BaseModel):
    topic: str
    doc_types: list[str]
    asset: str | None
    written_before: datetime


class RagSearchResponse(BaseModel):
    status: Literal["ok", "insufficient"]
    cached: bool
    index_version: int
    attempts: int
    queries: list[str]
    chunks: list[RagChunk]
    best_score: float | None
    suggestion: RagSuggestion | None


def create_app(
    settings: WorkerSettings,
    embedder_factory: EmbedderFactory,
    search_service_factory: SearchServiceFactory | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        embedder = embedder_factory(settings)
        application.state.embedder = embedder
        application.state.search_service = (
            None if search_service_factory is None else search_service_factory(embedder)
        )
        yield

    application = FastAPI(
        title="ml-worker",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @application.get("/health")
    def health(request: Request) -> HealthResponse:
        embedder = _embedder(request)
        return HealthResponse(
            status="ok",
            model=embedder.model_name,
            dimension=embedder.dimension,
            rag_search=_search_service(request) is not None,
        )

    @application.post("/embed")
    def embed(payload: EmbedRequest, request: Request) -> EmbedResponse:
        _validate_texts(payload.texts, settings)
        embedder = _embedder(request)
        vectors = embedder.embed(payload.texts)
        return EmbedResponse(
            model=embedder.model_name,
            dimension=embedder.dimension,
            embeddings=vectors,
        )

    @application.post("/rag/search")
    def rag_search(payload: RagSearchRequest, request: Request) -> RagSearchResponse:
        service = _search_service(request)
        if service is None:
            raise HTTPException(status_code=503, detail="RAG search is not configured")
        search_request = SearchRequest(
            query=payload.query,
            filters=SearchFilters(
                as_of=payload.as_of,
                doc_types=tuple(sorted(set(payload.doc_types))),
                asset=payload.asset,
            ),
            top_k=payload.top_k,
        )
        try:
            outcome = service.search(search_request)
        except SearchStoreError as error:
            logger.warning("RAG search failed: %s", error)
            raise HTTPException(
                status_code=503, detail="knowledge index is unavailable"
            ) from error
        except (EmbeddingError, RerankError) as error:
            logger.warning("RAG search failed: %s", type(error).__name__)
            raise HTTPException(
                status_code=503, detail="search model failed"
            ) from error
        return _search_response(outcome)

    return application


def _embedder(request: Request) -> Embedder:
    embedder: Embedder = request.app.state.embedder
    return embedder


def _search_service(request: Request) -> SearchService | None:
    service: SearchService | None = request.app.state.search_service
    return service


def _search_response(outcome: SearchOutcome) -> RagSearchResponse:
    suggestion = outcome.suggestion
    return RagSearchResponse(
        status="ok" if outcome.status is SearchStatus.OK else "insufficient",
        cached=outcome.cached,
        index_version=outcome.index_version,
        attempts=outcome.attempts,
        queries=list(outcome.queries),
        chunks=[_chunk(chunk) for chunk in outcome.chunks],
        best_score=outcome.best_score,
        suggestion=None
        if suggestion is None
        else RagSuggestion(
            topic=suggestion.topic,
            doc_types=list(suggestion.doc_types),
            asset=suggestion.asset,
            written_before=suggestion.written_before,
        ),
    )


def _chunk(chunk: ResultChunk) -> RagChunk:
    return RagChunk(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        title=chunk.title,
        source_path=chunk.source_path,
        doc_type=chunk.doc_type,
        asset=chunk.asset,
        written_at=chunk.written_at,
        section=chunk.section,
        content=chunk.content,
        score=chunk.score,
    )


def _validate_texts(texts: list[str], settings: WorkerSettings) -> None:
    if not texts:
        raise HTTPException(status_code=422, detail="texts must not be empty")
    if len(texts) > settings.max_texts_per_request:
        raise HTTPException(
            status_code=422,
            detail=f"texts must hold at most {settings.max_texts_per_request} items",
        )
    for index, text in enumerate(texts):
        if not text.strip():
            raise HTTPException(
                status_code=422, detail=f"texts[{index}] must not be blank"
            )
        if len(text) > settings.max_characters_per_text:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"texts[{index}] must hold at most "
                    f"{settings.max_characters_per_text} characters"
                ),
            )
