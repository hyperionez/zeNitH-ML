import logging
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from ml_worker.config import QuerySettings
from ml_worker.embedding import Embedder
from ml_worker.rag.cache import (
    CacheScope,
    QueryCache,
    QueryCacheError,
    cache_key,
    normalize_query,
)
from ml_worker.rag.gemini import GeminiError
from ml_worker.rag.reranker import Reranker
from ml_worker.rag.retrieval import Candidate, SearchFilters, SearchStore
from ml_worker.rag.rewrite import QueryRewriter
from ml_worker.rag.traces import (
    RewriteMode,
    TraceRecord,
    TraceStatus,
    TraceStore,
    TraceStoreError,
)

MAX_ATTEMPTS = 3
MIN_GOOD_CHUNKS = 1
RECURSION_LIMIT = 4 * MAX_ATTEMPTS + 4

logger = logging.getLogger("ml_worker.rag.query")

Clock = Callable[[], float]


class SearchStatus(StrEnum):
    OK = "ok"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class SearchRequest:
    query: str
    filters: SearchFilters
    top_k: int


@dataclass(frozen=True)
class ResultChunk:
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

    @classmethod
    def from_candidate(cls, candidate: Candidate, score: float) -> "ResultChunk":
        return cls(
            chunk_id=candidate.chunk_id,
            doc_id=candidate.doc_id,
            title=candidate.title,
            source_path=candidate.source_path,
            doc_type=candidate.doc_type,
            asset=candidate.asset,
            written_at=candidate.written_at,
            section=candidate.section,
            content=candidate.content,
            score=score,
        )

    def to_json(self) -> dict[str, object]:
        return {
            "chunk_id": str(self.chunk_id),
            "doc_id": str(self.doc_id),
            "title": self.title,
            "source_path": self.source_path,
            "doc_type": self.doc_type,
            "asset": self.asset,
            "written_at": self.written_at.isoformat(),
            "section": self.section,
            "content": self.content,
            "score": self.score,
        }

    @classmethod
    def from_json(cls, value: object) -> "ResultChunk":
        if not isinstance(value, dict):
            raise ValueError("cached chunk is not an object")
        asset = value.get("asset")
        score = value.get("score")
        if not (asset is None or isinstance(asset, str)) or not isinstance(
            score, (int, float)
        ):
            raise ValueError("cached chunk has fields of an unexpected type")
        return cls(
            chunk_id=uuid.UUID(_text(value, "chunk_id")),
            doc_id=uuid.UUID(_text(value, "doc_id")),
            title=_text(value, "title"),
            source_path=_text(value, "source_path"),
            doc_type=_text(value, "doc_type"),
            asset=asset,
            written_at=datetime.fromisoformat(_text(value, "written_at")),
            section=_text(value, "section"),
            content=_text(value, "content"),
            score=float(score),
        )


@dataclass(frozen=True)
class Suggestion:
    topic: str
    doc_types: tuple[str, ...]
    asset: str | None
    written_before: datetime


@dataclass(frozen=True)
class SearchOutcome:
    status: SearchStatus
    cached: bool
    index_version: int
    attempts: int
    queries: tuple[str, ...]
    chunks: tuple[ResultChunk, ...]
    best_score: float | None
    suggestion: Suggestion | None


@dataclass(frozen=True)
class QueryStores:
    search: SearchStore
    cache: QueryCache
    traces: TraceStore


StoresFactory = Callable[[], AbstractContextManager[QueryStores]]


@dataclass(frozen=True)
class AttemptPlan:
    query: str
    filters: SearchFilters
    candidate_limit: int


@dataclass(frozen=True)
class GraphContext:
    store: SearchStore


class GraphState(TypedDict):
    question: str
    filters: SearchFilters
    plan: AttemptPlan
    tried_plans: list[AttemptPlan]
    candidates: list[Candidate]
    passing: dict[uuid.UUID, ResultChunk]
    closest: ResultChunk | None
    best_score: float | None
    rewrite_mode: RewriteMode
    exhausted: bool
    stages: list[dict[str, object]]


class SearchService:
    def __init__(
        self,
        settings: QuerySettings,
        embedder: Embedder,
        reranker: Reranker,
        rewriter: QueryRewriter,
        stores_factory: StoresFactory,
        clock: Clock = time.perf_counter,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._reranker = reranker
        self._rewriter = rewriter
        self._stores_factory = stores_factory
        self._clock = clock
        self._graph = self._build_graph()

    def search(self, request: SearchRequest) -> SearchOutcome:
        started = self._clock()
        with self._stores_factory() as stores:
            version = stores.search.index_version()
            visibility = stores.search.visibility(request.filters.as_of)
            scope = CacheScope(
                index_version=version,
                visibility=visibility,
                top_k=request.top_k,
                score_threshold=self._settings.score_threshold,
                reranker_name=self._reranker.model_name,
            )
            key = cache_key(normalize_query(request.query), request.filters, scope)
            cached = self._cached_outcome(stores.cache, key, version, request)
            if cached is not None:
                self._record(
                    stores.traces,
                    _trace(key, cached, RewriteMode.NONE, self._elapsed(started), []),
                )
                return cached
            try:
                state = self._run_graph(request, stores.search)
            except Exception:
                self._record(
                    stores.traces,
                    TraceRecord(
                        cache_key=key,
                        index_version=version,
                        status=TraceStatus.ERROR,
                        cached=False,
                        attempts=0,
                        rewrite_mode=RewriteMode.NONE,
                        chunk_count=0,
                        top_score=None,
                        total_ms=self._elapsed(started),
                        stages=[],
                    ),
                )
                raise
            outcome = _outcome(request, state, version)
            if outcome.status is SearchStatus.OK:
                self._store(stores, key, version, outcome)
            self._record(
                stores.traces,
                _trace(
                    key,
                    outcome,
                    state["rewrite_mode"],
                    self._elapsed(started),
                    state["stages"],
                ),
            )
            return outcome

    def _run_graph(self, request: SearchRequest, store: SearchStore) -> GraphState:
        initial: GraphState = {
            "question": request.query,
            "filters": request.filters,
            "plan": AttemptPlan(
                query=request.query,
                filters=request.filters,
                candidate_limit=self._settings.candidate_count,
            ),
            "tried_plans": [],
            "candidates": [],
            "passing": {},
            "closest": None,
            "best_score": None,
            "rewrite_mode": RewriteMode.NONE,
            "exhausted": False,
            "stages": [],
        }
        result = self._graph.invoke(
            initial,
            config={"recursion_limit": RECURSION_LIMIT},
            context=GraphContext(store=store),
        )
        return cast(GraphState, result)

    def _build_graph(
        self,
    ) -> CompiledStateGraph[GraphState, GraphContext, GraphState, GraphState]:
        builder = StateGraph(GraphState, context_schema=GraphContext)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("rerank", self._rerank)
        builder.add_node("rewrite", self._rewrite)
        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "rerank")
        builder.add_conditional_edges(
            "rerank", self._after_rerank, {"rewrite": "rewrite", "finish": END}
        )
        builder.add_conditional_edges(
            "rewrite", self._after_rewrite, {"retrieve": "retrieve", "finish": END}
        )
        return builder.compile()

    def _retrieve(
        self, state: GraphState, runtime: Runtime[GraphContext]
    ) -> dict[str, object]:
        plan = state["plan"]
        started = self._clock()
        vectors = self._embedder.embed([plan.query])
        embedded = self._clock()
        candidates = runtime.context.store.hybrid_search(
            vectors[0],
            plan.query,
            plan.filters,
            plan.candidate_limit,
            self._settings.rrf_k,
        )
        finished = self._clock()
        stage: dict[str, object] = {
            "step": "retrieve",
            "attempt": len(state["tried_plans"]) + 1,
            "filtered": bool(plan.filters.doc_types or plan.filters.asset),
            "candidate_limit": plan.candidate_limit,
            "candidates": len(candidates),
            "embed_ms": _milliseconds(embedded - started),
            "search_ms": _milliseconds(finished - embedded),
        }
        return {
            "candidates": candidates,
            "tried_plans": [*state["tried_plans"], plan],
            "stages": [*state["stages"], stage],
        }

    def _rerank(self, state: GraphState) -> dict[str, object]:
        candidates = state["candidates"]
        started = self._clock()
        scores = self._reranker.score(
            state["question"], [candidate.rerank_text() for candidate in candidates]
        )
        finished = self._clock()
        passing = dict(state["passing"])
        closest = state["closest"]
        threshold = self._settings.score_threshold
        for candidate, score in zip(candidates, scores, strict=True):
            if closest is None or closest.score < score:
                closest = ResultChunk.from_candidate(candidate, score)
            if score < threshold:
                continue
            previous = passing.get(candidate.chunk_id)
            if previous is None or previous.score < score:
                passing[candidate.chunk_id] = ResultChunk.from_candidate(
                    candidate, score
                )
        attempt_best = max(scores, default=None)
        best = state["best_score"]
        if attempt_best is not None and (best is None or attempt_best > best):
            best = attempt_best
        stage: dict[str, object] = {
            "step": "rerank",
            "attempt": len(state["tried_plans"]),
            "scored": len(scores),
            "passing": sum(1 for score in scores if score >= threshold),
            "top_score": attempt_best,
            "rerank_ms": _milliseconds(finished - started),
        }
        return {
            "passing": passing,
            "closest": closest,
            "best_score": best,
            "stages": [*state["stages"], stage],
        }

    def _after_rerank(self, state: GraphState) -> str:
        if len(state["passing"]) >= MIN_GOOD_CHUNKS:
            return "finish"
        if len(state["tried_plans"]) >= MAX_ATTEMPTS:
            return "finish"
        return "rewrite"

    def _rewrite(self, state: GraphState) -> dict[str, object]:
        started = self._clock()
        widened = self._settings.widened_candidate_count
        mode = self._rewriter.mode
        query: str | None = None
        failure: str | None = None
        if mode is RewriteMode.LLM:
            try:
                query = self._rewriter.rewrite(
                    state["question"], [plan.query for plan in state["tried_plans"]]
                )
            except GeminiError as error:
                failure = error.kind.value
        if query is not None:
            plan = AttemptPlan(
                query=query, filters=state["filters"], candidate_limit=widened
            )
            used = RewriteMode.LLM
        else:
            plan = AttemptPlan(
                query=state["question"],
                filters=state["filters"].relaxed(),
                candidate_limit=widened,
            )
            used = RewriteMode.RELAXED
        exhausted = plan in state["tried_plans"]
        stage: dict[str, object] = {
            "step": "rewrite",
            "attempt": len(state["tried_plans"]) + 1,
            "mode": used.value,
            "llm_failure": failure,
            "exhausted": exhausted,
            "rewrite_ms": _milliseconds(self._clock() - started),
        }
        overall = state["rewrite_mode"]
        if overall is not RewriteMode.LLM:
            overall = used
        return {
            "plan": plan,
            "exhausted": exhausted,
            "rewrite_mode": overall,
            "stages": [*state["stages"], stage],
        }

    def _after_rewrite(self, state: GraphState) -> str:
        return "finish" if state["exhausted"] else "retrieve"

    def _cached_outcome(
        self,
        cache: QueryCache,
        key: bytes,
        version: int,
        request: SearchRequest,
    ) -> SearchOutcome | None:
        try:
            stored = cache.get(key, version)
        except QueryCacheError as error:
            logger.warning("cache lookup skipped: %s", error)
            return None
        if stored is None:
            return None
        try:
            return _outcome_from_cache(stored, version, request)
        except (ValueError, TypeError):
            logger.warning("cache entry ignored: it has an unexpected shape")
            return None

    def _store(
        self, stores: QueryStores, key: bytes, version: int, outcome: SearchOutcome
    ) -> None:
        try:
            if stores.search.index_version() != version:
                return
            stores.cache.put(
                key,
                version,
                {
                    "attempts": outcome.attempts,
                    "best_score": outcome.best_score,
                    "chunks": [chunk.to_json() for chunk in outcome.chunks],
                },
            )
        except QueryCacheError as error:
            logger.warning("cache write skipped: %s", error)

    def _record(self, traces: TraceStore, trace: TraceRecord) -> None:
        try:
            traces.record(trace)
        except TraceStoreError as error:
            logger.warning("trace skipped: %s", error)

    def _elapsed(self, started: float) -> int:
        return _milliseconds(self._clock() - started)


def _outcome(request: SearchRequest, state: GraphState, version: int) -> SearchOutcome:
    ranked = sorted(
        state["passing"].values(),
        key=lambda chunk: (-chunk.score, str(chunk.chunk_id)),
    )
    enough = len(ranked) >= MIN_GOOD_CHUNKS
    if enough:
        chunks = tuple(ranked[: request.top_k])
    else:
        closest = state["closest"]
        chunks = () if closest is None else (closest,)
    return SearchOutcome(
        status=SearchStatus.OK if enough else SearchStatus.INSUFFICIENT,
        cached=False,
        index_version=version,
        attempts=len(state["tried_plans"]),
        queries=tuple(plan.query for plan in state["tried_plans"]),
        chunks=chunks,
        best_score=state["best_score"],
        suggestion=None if enough else _suggestion(request),
    )


def _outcome_from_cache(
    stored: Mapping[str, object], version: int, request: SearchRequest
) -> SearchOutcome:
    attempts = stored.get("attempts")
    best_score = stored.get("best_score")
    chunks = stored.get("chunks")
    if not isinstance(attempts, int) or not isinstance(chunks, list):
        raise ValueError("cached result is missing attempts or chunks")
    if not (best_score is None or isinstance(best_score, (int, float))):
        raise ValueError("cached best score has an unexpected type")
    return SearchOutcome(
        status=SearchStatus.OK,
        cached=True,
        index_version=version,
        attempts=attempts,
        queries=(request.query,),
        chunks=tuple(ResultChunk.from_json(chunk) for chunk in chunks),
        best_score=None if best_score is None else float(best_score),
        suggestion=None,
    )


def _suggestion(request: SearchRequest) -> Suggestion:
    return Suggestion(
        topic=request.query,
        doc_types=request.filters.doc_types,
        asset=request.filters.asset,
        written_before=request.filters.as_of,
    )


def _trace(
    key: bytes,
    outcome: SearchOutcome,
    rewrite_mode: RewriteMode,
    total_ms: int,
    stages: Sequence[Mapping[str, object]],
) -> TraceRecord:
    return TraceRecord(
        cache_key=key,
        index_version=outcome.index_version,
        status=(
            TraceStatus.OK
            if outcome.status is SearchStatus.OK
            else TraceStatus.INSUFFICIENT
        ),
        cached=outcome.cached,
        attempts=outcome.attempts if not outcome.cached else 0,
        rewrite_mode=rewrite_mode,
        chunk_count=len(outcome.chunks),
        top_score=outcome.best_score,
        total_ms=total_ms,
        stages=stages,
    )


def _milliseconds(seconds: float) -> int:
    return max(0, round(seconds * 1000))


def _text(value: dict[object, object], name: str) -> str:
    field = value.get(name)
    if not isinstance(field, str):
        raise ValueError(f"cached chunk field {name} is not text")
    return field
