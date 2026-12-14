from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient

from ml_worker.app import create_app
from ml_worker.config import (
    DEFAULT_CANDIDATE_COUNT,
    DEFAULT_CONTEXT_MODEL,
    DEFAULT_GEMINI_BASE_URL,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_MAX_TOKENS,
    DEFAULT_RERANKER_NAME,
    DEFAULT_RERANKER_REVISION,
    DEFAULT_REWRITE_MAX_RETRIES,
    DEFAULT_RRF_K,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_TRACE_RETENTION_DAYS,
    DEFAULT_WIDENED_CANDIDATE_COUNT,
    ConfigurationError,
    QuerySettings,
    WorkerSettings,
)
from ml_worker.embedding import EmbeddingError
from ml_worker.rag.agent import (
    QueryStores,
    ResultChunk,
    SearchRequest,
    SearchService,
    SearchStatus,
)
from ml_worker.rag.cache import (
    CacheScope,
    PostgresQueryCache,
    QueryCacheError,
    cache_key,
    normalize_query,
)
from ml_worker.rag.gemini import (
    MAX_RESPONSE_BYTES,
    GeminiClient,
    GeminiError,
    GeminiErrorKind,
)
from ml_worker.rag.privacy import BillingTier, DatabaseClass
from ml_worker.rag.reranker import CrossEncoderReranker, RerankError
from ml_worker.rag.retrieval import (
    Candidate,
    PostgresSearchStore,
    SearchFilters,
    SearchStoreError,
    Visibility,
)
from ml_worker.rag.rewrite import GeminiQueryRewriter, RelaxingRewriter
from ml_worker.rag.store import vector_literal
from ml_worker.rag.traces import (
    PostgresTraceStore,
    RewriteMode,
    TraceRecord,
    TraceStatus,
    TraceStoreError,
)

EMBEDDING_DIMENSION = 1024
MIGRATIONS_DIR = (
    Path(__file__).resolve().parents[2]
    / "portofolio-be"
    / "crates"
    / "adapter-postgres"
    / "migrations"
)


def utc_time(
    year: int, month: int, day: int, hour: int = 0, minute: int = 0
) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def unit_vector(axis: int) -> list[float]:
    values = [0.0] * EMBEDDING_DIMENSION
    values[axis] = 1.0
    return values


def make_candidate(
    chunk_uuid: uuid.UUID | None = None,
    doc_uuid: uuid.UUID | None = None,
    title: str = "Bitcoin Thesis",
    source_path: str = "thesis/btc.md",
    doc_type: str = "thesis",
    asset: str | None = "BTC",
    written_at: datetime | None = None,
    section: str = "Supply",
    content: str = "Halving lowers newly issued supply.",
    context_prefix: str | None = "Bitcoin thesis note on halving.",
    fusion_score: float = 0.03,
) -> Candidate:
    return Candidate(
        chunk_id=chunk_uuid or uuid.uuid4(),
        doc_id=doc_uuid or uuid.uuid4(),
        title=title,
        source_path=source_path,
        doc_type=doc_type,
        asset=asset,
        written_at=written_at or utc_time(2026, 6, 1),
        section=section,
        content=content,
        context_prefix=context_prefix,
        fusion_score=fusion_score,
    )


class FakeEmbedder:
    def __init__(self, fail_with: Exception | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_with = fail_with

    @property
    def model_name(self) -> str:
        return "fake/bge-m3"

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIMENSION

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail_with is not None:
            raise self.fail_with
        return [unit_vector(0) for _ in texts]


class FakeReranker:
    def __init__(
        self,
        scores_by_call: Sequence[Sequence[float]] = (),
        fail_with: Exception | None = None,
        model_name: str = "fake/reranker",
    ) -> None:
        self._model_name = model_name
        self._scores_by_call = [list(row) for row in scores_by_call]
        self.fail_with = fail_with
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        call_index = len(self.calls)
        self.calls.append((query, list(passages)))
        if self.fail_with is not None:
            raise self.fail_with
        if not passages:
            return []
        if call_index < len(self._scores_by_call):
            return list(self._scores_by_call[call_index])
        return [0.0 for _ in passages]


class FakeRewriter:
    def __init__(
        self,
        mode: RewriteMode = RewriteMode.LLM,
        outcomes: Sequence[str | None | Exception] = (),
    ) -> None:
        self._mode = mode
        self._outcomes = list(outcomes)
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def mode(self) -> RewriteMode:
        return self._mode

    def rewrite(self, question: str, tried: Sequence[str]) -> str | None:
        call_index = len(self.calls)
        self.calls.append((question, list(tried)))
        if call_index >= len(self._outcomes):
            return None
        outcome = self._outcomes[call_index]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeSearchStore:
    def __init__(
        self,
        versions: Sequence[int] = (1,),
        visibility_value: Visibility | None = None,
        batches: Sequence[Sequence[Candidate]] = (),
        fail_search: Exception | None = None,
        fail_version_on_call: int | None = None,
    ) -> None:
        self._versions = list(versions)
        self._version_index = 0
        self._visibility = visibility_value or Visibility(
            document_count=2, latest_written_at=utc_time(2026, 6, 1)
        )
        self._batches = [list(batch) for batch in batches]
        self.fail_search = fail_search
        self.fail_version_on_call = fail_version_on_call
        self.search_calls: list[tuple[str, SearchFilters, int, int]] = []

    def index_version(self) -> int:
        call_number = self._version_index + 1
        self._version_index += 1
        if (
            self.fail_version_on_call is not None
            and call_number == self.fail_version_on_call
        ):
            raise SearchStoreError("transient version check failure")
        if call_number - 1 < len(self._versions):
            return self._versions[call_number - 1]
        return self._versions[-1]

    def visibility(self, as_of: datetime) -> Visibility:
        return self._visibility

    def hybrid_search(
        self,
        embedding: Sequence[float],
        text: str,
        filters: SearchFilters,
        limit: int,
        rrf_k: int,
    ) -> list[Candidate]:
        call_index = len(self.search_calls)
        self.search_calls.append((text, filters, limit, rrf_k))
        if self.fail_search is not None:
            raise self.fail_search
        if call_index < len(self._batches):
            return list(self._batches[call_index])
        return []


class FakeQueryCache:
    def __init__(
        self,
        initial: dict[tuple[bytes, int], dict[str, object]] | None = None,
        fail_get: Exception | None = None,
        fail_put: Exception | None = None,
    ) -> None:
        self.entries: dict[tuple[bytes, int], dict[str, object]] = dict(initial or {})
        self.fail_get = fail_get
        self.fail_put = fail_put
        self.put_calls: list[tuple[bytes, int, dict[str, object]]] = []

    def get(self, key: bytes, index_version: int) -> Mapping[str, object] | None:
        if self.fail_get is not None:
            raise self.fail_get
        return self.entries.get((key, index_version))

    def put(self, key: bytes, index_version: int, result: Mapping[str, object]) -> None:
        if self.fail_put is not None:
            raise self.fail_put
        copied = dict(result)
        self.entries[(key, index_version)] = copied
        self.put_calls.append((key, index_version, copied))


class FakeTraceStore:
    def __init__(self, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.records: list[TraceRecord] = []

    def record(self, trace: TraceRecord) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.records.append(trace)


def make_stores_factory(
    search: FakeSearchStore,
    cache: FakeQueryCache,
    traces: FakeTraceStore,
):
    @contextmanager
    def factory() -> Iterator[QueryStores]:
        yield QueryStores(search=search, cache=cache, traces=traces)

    return factory


class SteppingClock:
    def __init__(self, step: float = 0.01) -> None:
        self.current = 0.0
        self.step = step

    def __call__(self) -> float:
        value = self.current
        self.current += self.step
        return value


def test_search_service_cache_hit_skips_graph_and_records_zero_attempts() -> None:
    as_of = utc_time(2026, 7, 1)
    filters = SearchFilters(as_of=as_of, doc_types=("thesis",), asset="BTC")
    visibility = Visibility(document_count=3, latest_written_at=utc_time(2026, 6, 15))
    settings = QuerySettings(score_threshold=0.3)
    embedder = FakeEmbedder()
    reranker = FakeReranker()
    rewriter = RelaxingRewriter()
    search_store = FakeSearchStore(versions=(4,), visibility_value=visibility)

    cached_chunk = ResultChunk.from_candidate(make_candidate(title="Cached"), 0.88)
    scope = CacheScope(
        index_version=4,
        visibility=visibility,
        top_k=5,
        score_threshold=settings.score_threshold,
        reranker_name=reranker.model_name,
    )
    expected_key = cache_key(normalize_query("  HALVING  btc "), filters, scope)
    cache = FakeQueryCache(
        initial={
            (expected_key, 4): {
                "attempts": 2,
                "best_score": 0.88,
                "chunks": [cached_chunk.to_json()],
            }
        }
    )
    traces = FakeTraceStore()
    service = SearchService(
        settings=settings,
        embedder=embedder,
        reranker=reranker,
        rewriter=rewriter,
        stores_factory=make_stores_factory(search_store, cache, traces),
        clock=SteppingClock(),
    )

    outcome = service.search(
        SearchRequest(query="  HALVING  btc ", filters=filters, top_k=5)
    )

    assert outcome.status is SearchStatus.OK
    assert outcome.cached is True
    assert outcome.index_version == 4
    assert outcome.attempts == 2
    assert outcome.queries == ("  HALVING  btc ",)
    assert outcome.chunks == (cached_chunk,)
    assert outcome.best_score == pytest.approx(0.88)
    assert outcome.suggestion is None
    assert embedder.calls == []
    assert search_store.search_calls == []
    assert reranker.calls == []
    assert len(traces.records) == 1
    assert traces.records[0].status is TraceStatus.OK
    assert traces.records[0].cached is True
    assert traces.records[0].attempts == 0
    assert traces.records[0].rewrite_mode is RewriteMode.NONE
    assert list(traces.records[0].stages) == []


def test_search_service_accepts_single_passing_chunk_on_first_attempt_and_caches() -> (
    None
):
    as_of = utc_time(2026, 7, 1)
    candidate_one = make_candidate(title="First")
    candidate_two = make_candidate(title="Second")
    search_store = FakeSearchStore(
        versions=(7, 7), batches=([candidate_one, candidate_two],)
    )
    embedder = FakeEmbedder()
    reranker = FakeReranker(scores_by_call=([0.30, 0.29],))
    rewriter = FakeRewriter(outcomes=("unused",))
    cache = FakeQueryCache()
    traces = FakeTraceStore()
    service = SearchService(
        settings=QuerySettings(score_threshold=0.30),
        embedder=embedder,
        reranker=reranker,
        rewriter=rewriter,
        stores_factory=make_stores_factory(search_store, cache, traces),
        clock=SteppingClock(),
    )

    outcome = service.search(
        SearchRequest(
            query="halving supply", filters=SearchFilters(as_of=as_of), top_k=5
        )
    )

    assert outcome.status is SearchStatus.OK
    assert outcome.cached is False
    assert outcome.attempts == 1
    assert outcome.queries == ("halving supply",)
    assert len(outcome.chunks) == 1
    assert outcome.chunks[0].chunk_id == candidate_one.chunk_id
    assert outcome.chunks[0].score == pytest.approx(0.30)
    assert outcome.best_score == pytest.approx(0.30)
    assert outcome.suggestion is None
    assert rewriter.calls == []
    assert len(cache.put_calls) == 1
    assert len(traces.records) == 1
    assert traces.records[0].attempts == 1
    assert traces.records[0].rewrite_mode is RewriteMode.NONE
    assert traces.records[0].chunk_count == 1


def test_search_service_sorts_by_score_then_chunk_id_and_limits_top_k() -> None:
    as_of = utc_time(2026, 7, 1)
    low_id = uuid.UUID("00000000-0000-0000-0000-000000000001")
    high_id = uuid.UUID("00000000-0000-0000-0000-000000000002")
    top_id = uuid.UUID("00000000-0000-0000-0000-000000000003")
    candidates = [
        make_candidate(chunk_uuid=high_id, title="Tie High"),
        make_candidate(chunk_uuid=low_id, title="Tie Low"),
        make_candidate(chunk_uuid=top_id, title="Best"),
    ]
    service = SearchService(
        settings=QuerySettings(score_threshold=0.3),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(scores_by_call=([0.6, 0.6, 0.9],)),
        rewriter=RelaxingRewriter(),
        stores_factory=make_stores_factory(
            FakeSearchStore(versions=(1, 1), batches=(candidates,)),
            FakeQueryCache(),
            FakeTraceStore(),
        ),
        clock=SteppingClock(),
    )

    outcome = service.search(
        SearchRequest(query="order test", filters=SearchFilters(as_of=as_of), top_k=2)
    )

    assert outcome.status is SearchStatus.OK
    assert [chunk.chunk_id for chunk in outcome.chunks] == [top_id, low_id]
    assert outcome.best_score == pytest.approx(0.9)


def test_search_service_llm_rewrite_succeeds_on_third_attempt_and_reranks_original_question() -> (
    None
):
    as_of = utc_time(2026, 7, 1)
    filters = SearchFilters(as_of=as_of, doc_types=("thesis",), asset="BTC")
    weak_one = make_candidate(title="Weak One")
    weak_two = make_candidate(title="Weak Two")
    strong_three = make_candidate(title="Strong Three")
    search_store = FakeSearchStore(
        versions=(2, 2), batches=([weak_one], [weak_two], [strong_three])
    )
    reranker = FakeReranker(scores_by_call=([0.15], [0.22], [0.74]))
    rewriter = FakeRewriter(
        mode=RewriteMode.LLM, outcomes=("bitcoin issuance", "btc block reward")
    )
    cache = FakeQueryCache()
    traces = FakeTraceStore()
    service = SearchService(
        settings=QuerySettings(
            candidate_count=15, widened_candidate_count=35, score_threshold=0.3
        ),
        embedder=FakeEmbedder(),
        reranker=reranker,
        rewriter=rewriter,
        stores_factory=make_stores_factory(search_store, cache, traces),
        clock=SteppingClock(),
    )

    outcome = service.search(
        SearchRequest(query="dampak halving", filters=filters, top_k=5)
    )

    assert outcome.status is SearchStatus.OK
    assert outcome.attempts == 3
    assert outcome.queries == ("dampak halving", "bitcoin issuance", "btc block reward")
    assert [chunk.chunk_id for chunk in outcome.chunks] == [strong_three.chunk_id]
    assert all(call[0] == "dampak halving" for call in reranker.calls)
    assert [call[2] for call in search_store.search_calls] == [15, 35, 35]
    assert [call[1] for call in search_store.search_calls] == [
        filters,
        filters,
        filters,
    ]
    assert traces.records[0].rewrite_mode is RewriteMode.LLM
    assert len(cache.put_calls) == 1


def test_search_service_insufficient_stops_at_three_returns_single_closest_chunk_and_skips_cache() -> (
    None
):
    as_of = utc_time(2026, 7, 1)
    filters = SearchFilters(as_of=as_of, doc_types=("journal",), asset="ETH")
    chunk_one = make_candidate(title="Attempt One")
    chunk_two = make_candidate(title="Attempt Two Best")
    chunk_three = make_candidate(title="Attempt Three")
    search_store = FakeSearchStore(
        versions=(3, 3), batches=([chunk_one], [chunk_two], [chunk_three])
    )
    reranker = FakeReranker(scores_by_call=([0.12], [0.28], [0.19]))
    rewriter = FakeRewriter(
        mode=RewriteMode.LLM,
        outcomes=("eth staking", "ethereum validator yield", "unused fourth"),
    )
    cache = FakeQueryCache()
    traces = FakeTraceStore()
    service = SearchService(
        settings=QuerySettings(score_threshold=0.3),
        embedder=FakeEmbedder(),
        reranker=reranker,
        rewriter=rewriter,
        stores_factory=make_stores_factory(search_store, cache, traces),
        clock=SteppingClock(),
    )

    outcome = service.search(
        SearchRequest(query="yield staking", filters=filters, top_k=5)
    )

    assert outcome.status is SearchStatus.INSUFFICIENT
    assert outcome.attempts == 3
    assert len(outcome.chunks) == 1
    assert outcome.chunks[0].chunk_id == chunk_two.chunk_id
    assert outcome.chunks[0].score == pytest.approx(0.28)
    assert outcome.best_score == pytest.approx(0.28)
    assert outcome.suggestion is not None
    assert outcome.suggestion.topic == "yield staking"
    assert outcome.suggestion.doc_types == ("journal",)
    assert outcome.suggestion.asset == "ETH"
    assert outcome.suggestion.written_before == as_of
    assert cache.put_calls == []
    assert traces.records[0].status is TraceStatus.INSUFFICIENT
    assert traces.records[0].chunk_count == 1
    assert traces.records[0].attempts == 3


def test_search_service_insufficient_without_candidates_returns_empty_chunks() -> None:
    as_of = utc_time(2026, 7, 1)
    service = SearchService(
        settings=QuerySettings(candidate_count=20, widened_candidate_count=20),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        rewriter=RelaxingRewriter(),
        stores_factory=make_stores_factory(
            FakeSearchStore(versions=(1, 1), batches=([],)),
            FakeQueryCache(),
            FakeTraceStore(),
        ),
        clock=SteppingClock(),
    )

    outcome = service.search(
        SearchRequest(
            query="unknown topic", filters=SearchFilters(as_of=as_of), top_k=5
        )
    )

    assert outcome.status is SearchStatus.INSUFFICIENT
    assert outcome.attempts == 1
    assert outcome.chunks == ()
    assert outcome.best_score is None
    assert outcome.suggestion is not None


def test_search_service_relaxed_mode_relaxes_filters_and_stops_when_plan_repeats() -> (
    None
):
    as_of = utc_time(2026, 7, 1)
    strict_filters = SearchFilters(as_of=as_of, doc_types=("thesis",), asset="BTC")
    relaxed_chunk = make_candidate(
        title="Relaxed Match", doc_type="research", asset="ETH"
    )
    search_store = FakeSearchStore(versions=(1, 1), batches=([], [relaxed_chunk]))
    reranker = FakeReranker(scores_by_call=([], [0.25]))
    traces = FakeTraceStore()
    service = SearchService(
        settings=QuerySettings(
            candidate_count=10, widened_candidate_count=25, score_threshold=0.3
        ),
        embedder=FakeEmbedder(),
        reranker=reranker,
        rewriter=RelaxingRewriter(),
        stores_factory=make_stores_factory(search_store, FakeQueryCache(), traces),
        clock=SteppingClock(),
    )

    outcome = service.search(
        SearchRequest(query="staking yield", filters=strict_filters, top_k=5)
    )

    assert outcome.status is SearchStatus.INSUFFICIENT
    assert outcome.attempts == 2
    assert len(search_store.search_calls) == 2
    assert search_store.search_calls[0][1] == strict_filters
    assert search_store.search_calls[0][2] == 10
    assert search_store.search_calls[1][1] == SearchFilters(as_of=as_of)
    assert search_store.search_calls[1][2] == 25
    assert [chunk.chunk_id for chunk in outcome.chunks] == [relaxed_chunk.chunk_id]
    assert traces.records[0].rewrite_mode is RewriteMode.RELAXED
    rewrite_stages = [
        stage for stage in traces.records[0].stages if stage["step"] == "rewrite"
    ]
    assert len(rewrite_stages) == 2
    assert rewrite_stages[0]["exhausted"] is False
    assert rewrite_stages[1]["exhausted"] is True


def test_search_service_skips_cache_write_when_index_version_changes_mid_search() -> (
    None
):
    as_of = utc_time(2026, 7, 1)
    candidate = make_candidate()
    cache = FakeQueryCache()
    service = SearchService(
        settings=QuerySettings(score_threshold=0.3),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(scores_by_call=([0.8],)),
        rewriter=RelaxingRewriter(),
        stores_factory=make_stores_factory(
            FakeSearchStore(versions=(5, 6), batches=([candidate],)),
            cache,
            FakeTraceStore(),
        ),
        clock=SteppingClock(),
    )

    outcome = service.search(
        SearchRequest(query="version race", filters=SearchFilters(as_of=as_of), top_k=5)
    )

    assert outcome.status is SearchStatus.OK
    assert outcome.index_version == 5
    assert cache.put_calls == []


def test_search_service_ignores_cache_and_trace_errors_and_malformed_cache_entries() -> (
    None
):
    as_of = utc_time(2026, 7, 1)
    candidate = make_candidate()
    cache_failing = FakeQueryCache(
        fail_get=QueryCacheError("read down"), fail_put=QueryCacheError("write down")
    )
    traces_failing = FakeTraceStore(fail_with=TraceStoreError("trace down"))
    service = SearchService(
        settings=QuerySettings(score_threshold=0.3),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(scores_by_call=([0.85],)),
        rewriter=RelaxingRewriter(),
        stores_factory=make_stores_factory(
            FakeSearchStore(versions=(1, 1), batches=([candidate],)),
            cache_failing,
            traces_failing,
        ),
        clock=SteppingClock(),
    )

    outcome = service.search(
        SearchRequest(query="resilient", filters=SearchFilters(as_of=as_of), top_k=5)
    )
    assert outcome.status is SearchStatus.OK
    assert outcome.cached is False

    visibility = Visibility(document_count=1, latest_written_at=utc_time(2026, 6, 1))
    scope = CacheScope(
        index_version=1,
        visibility=visibility,
        top_k=5,
        score_threshold=0.3,
        reranker_name="fake/reranker",
    )
    bad_key = cache_key(normalize_query("resilient"), SearchFilters(as_of=as_of), scope)
    malformed_cache = FakeQueryCache(
        initial={(bad_key, 1): {"attempts": "not-an-int", "chunks": "bad"}}
    )
    service_malformed = SearchService(
        settings=QuerySettings(score_threshold=0.3),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(scores_by_call=([0.75],)),
        rewriter=RelaxingRewriter(),
        stores_factory=make_stores_factory(
            FakeSearchStore(
                versions=(1, 1), visibility_value=visibility, batches=([candidate],)
            ),
            malformed_cache,
            FakeTraceStore(),
        ),
        clock=SteppingClock(),
    )
    recovered = service_malformed.search(
        SearchRequest(query="resilient", filters=SearchFilters(as_of=as_of), top_k=5)
    )
    assert recovered.status is SearchStatus.OK
    assert recovered.cached is False


def test_search_service_validates_cached_entries_boundaries_and_rejects_invalid_shapes() -> (
    None
):
    as_of = utc_time(2026, 7, 1, 12, 0)
    filters = SearchFilters(as_of=as_of)
    visibility = Visibility(document_count=1, latest_written_at=utc_time(2026, 6, 1))
    scope = CacheScope(
        index_version=1,
        visibility=visibility,
        top_k=1,
        score_threshold=0.3,
        reranker_name="fake/reranker",
    )
    target_key = cache_key(normalize_query("cache bounds"), filters, scope)
    jakarta = timezone(timedelta(hours=7))
    same_instant_other_tz = as_of.astimezone(jakarta)
    boundary_chunk = ResultChunk.from_candidate(
        make_candidate(written_at=same_instant_other_tz), 1.0
    )
    live_candidate = make_candidate(
        title="Live Fallback", written_at=utc_time(2026, 6, 1)
    )

    valid_entry: dict[str, object] = {
        "attempts": 3,
        "best_score": 0.0,
        "chunks": [boundary_chunk.to_json()],
    }
    hit_service = SearchService(
        settings=QuerySettings(score_threshold=0.3),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        rewriter=RelaxingRewriter(),
        stores_factory=make_stores_factory(
            FakeSearchStore(
                versions=(1, 1),
                visibility_value=visibility,
                batches=([live_candidate],),
            ),
            FakeQueryCache(initial={(target_key, 1): valid_entry}),
            FakeTraceStore(),
        ),
        clock=SteppingClock(),
    )
    hit_outcome = hit_service.search(
        SearchRequest(query="cache bounds", filters=filters, top_k=1)
    )
    assert hit_outcome.status is SearchStatus.OK
    assert hit_outcome.cached is True
    assert hit_outcome.attempts == 3
    assert hit_outcome.best_score == pytest.approx(0.0)
    assert hit_outcome.chunks[0].score == pytest.approx(1.0)

    valid_chunk_json = boundary_chunk.to_json()
    invalid_entries: list[dict[str, object]] = [
        {"attempts": True, "best_score": 0.5, "chunks": [valid_chunk_json]},
        {"attempts": 0, "best_score": 0.5, "chunks": [valid_chunk_json]},
        {"attempts": 4, "best_score": 0.5, "chunks": [valid_chunk_json]},
        {"attempts": 1, "best_score": True, "chunks": [valid_chunk_json]},
        {"attempts": 1, "best_score": float("nan"), "chunks": [valid_chunk_json]},
        {"attempts": 1, "best_score": -0.01, "chunks": [valid_chunk_json]},
        {"attempts": 1, "best_score": 1.01, "chunks": [valid_chunk_json]},
        {"attempts": 1, "best_score": 0.5, "chunks": []},
        {
            "attempts": 1,
            "best_score": 0.5,
            "chunks": [valid_chunk_json, valid_chunk_json],
        },
        {
            "attempts": 1,
            "best_score": 0.5,
            "chunks": [{**valid_chunk_json, "score": True}],
        },
        {
            "attempts": 1,
            "best_score": 0.5,
            "chunks": [{**valid_chunk_json, "score": float("inf")}],
        },
        {
            "attempts": 1,
            "best_score": 0.5,
            "chunks": [{**valid_chunk_json, "score": -0.1}],
        },
        {
            "attempts": 1,
            "best_score": 0.5,
            "chunks": [{**valid_chunk_json, "score": 1.5}],
        },
        {
            "attempts": 1,
            "best_score": 0.5,
            "chunks": [{**valid_chunk_json, "doc_type": "unknown"}],
        },
        {
            "attempts": 1,
            "best_score": 0.5,
            "chunks": [{**valid_chunk_json, "written_at": "2026-06-01T00:00:00"}],
        },
        {
            "attempts": 1,
            "best_score": 0.5,
            "chunks": [
                {
                    **valid_chunk_json,
                    "written_at": (as_of + timedelta(seconds=1)).isoformat(),
                }
            ],
        },
    ]

    for bad_entry in invalid_entries:
        fallback_service = SearchService(
            settings=QuerySettings(score_threshold=0.3),
            embedder=FakeEmbedder(),
            reranker=FakeReranker(scores_by_call=([0.85],)),
            rewriter=RelaxingRewriter(),
            stores_factory=make_stores_factory(
                FakeSearchStore(
                    versions=(1, 1),
                    visibility_value=visibility,
                    batches=([live_candidate],),
                ),
                FakeQueryCache(initial={(target_key, 1): bad_entry}),
                FakeTraceStore(),
            ),
            clock=SteppingClock(),
        )
        miss_outcome = fallback_service.search(
            SearchRequest(query="cache bounds", filters=filters, top_k=1)
        )
        assert miss_outcome.status is SearchStatus.OK, bad_entry
        assert miss_outcome.cached is False, bad_entry
        assert miss_outcome.chunks[0].chunk_id == live_candidate.chunk_id, bad_entry


def test_search_service_survives_version_check_error_during_cache_write() -> None:
    as_of = utc_time(2026, 7, 1)
    candidate = make_candidate()
    traces = FakeTraceStore()
    service = SearchService(
        settings=QuerySettings(score_threshold=0.3),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(scores_by_call=([0.85],)),
        rewriter=RelaxingRewriter(),
        stores_factory=make_stores_factory(
            FakeSearchStore(
                versions=(1,),
                batches=([candidate],),
                fail_version_on_call=2,
            ),
            FakeQueryCache(),
            traces,
        ),
        clock=SteppingClock(),
    )

    outcome = service.search(
        SearchRequest(
            query="version fail on store", filters=SearchFilters(as_of=as_of), top_k=5
        )
    )

    assert outcome.status is SearchStatus.OK
    assert outcome.cached is False
    assert len(traces.records) == 1
    assert traces.records[0].status is TraceStatus.OK


@pytest.mark.parametrize(
    "failure_target",
    ["store", "embedder", "reranker"],
)
def test_search_service_records_error_trace_and_reraises_backend_failures(
    failure_target: str,
) -> None:
    as_of = utc_time(2026, 7, 1)
    candidate = make_candidate()
    search_store = FakeSearchStore(
        versions=(9,),
        batches=([candidate],),
        fail_search=SearchStoreError("db down") if failure_target == "store" else None,
    )
    embedder = FakeEmbedder(
        fail_with=EmbeddingError("embed down") if failure_target == "embedder" else None
    )
    reranker = FakeReranker(
        fail_with=RerankError("rerank down") if failure_target == "reranker" else None
    )
    traces = FakeTraceStore()
    service = SearchService(
        settings=QuerySettings(),
        embedder=embedder,
        reranker=reranker,
        rewriter=RelaxingRewriter(),
        stores_factory=make_stores_factory(search_store, FakeQueryCache(), traces),
        clock=SteppingClock(),
    )

    expected_type = {
        "store": SearchStoreError,
        "embedder": EmbeddingError,
        "reranker": RerankError,
    }[failure_target]

    with pytest.raises(expected_type):
        service.search(
            SearchRequest(
                query="failure test", filters=SearchFilters(as_of=as_of), top_k=5
            )
        )

    assert len(traces.records) == 1
    assert traces.records[0].status is TraceStatus.ERROR
    assert traces.records[0].attempts == 0
    assert traces.records[0].index_version == 9
    assert traces.records[0].top_score is None


def test_search_service_falls_back_to_relaxed_on_gemini_error_and_records_llm_failure() -> (
    None
):
    as_of = utc_time(2026, 7, 1)
    filters = SearchFilters(as_of=as_of, doc_types=("thesis",), asset="BTC")
    relaxed_hit = make_candidate(title="Recovered")
    search_store = FakeSearchStore(versions=(1, 1), batches=([], [relaxed_hit]))
    reranker = FakeReranker(scores_by_call=([], [0.82]))
    rewriter = FakeRewriter(
        mode=RewriteMode.LLM,
        outcomes=(GeminiError(GeminiErrorKind.RATE_LIMITED, "429"),),
    )
    traces = FakeTraceStore()
    service = SearchService(
        settings=QuerySettings(score_threshold=0.3),
        embedder=FakeEmbedder(),
        reranker=reranker,
        rewriter=rewriter,
        stores_factory=make_stores_factory(search_store, FakeQueryCache(), traces),
        clock=SteppingClock(),
    )

    outcome = service.search(SearchRequest(query="halving", filters=filters, top_k=5))

    assert outcome.status is SearchStatus.OK
    assert outcome.attempts == 2
    assert search_store.search_calls[1][1] == SearchFilters(as_of=as_of)
    assert traces.records[0].rewrite_mode is RewriteMode.RELAXED
    rewrite_stages = [
        stage for stage in traces.records[0].stages if stage["step"] == "rewrite"
    ]
    assert len(rewrite_stages) == 1
    assert rewrite_stages[0]["mode"] == "relaxed"
    assert rewrite_stages[0]["llm_failure"] == "rate_limited"


def make_gemini_client(
    handler,
    max_retries: int = 1,
    requests_per_minute: int = 60,
    sleeps: list[float] | None = None,
) -> GeminiClient:
    recorded_sleeps = sleeps if sleeps is not None else []
    clock = SteppingClock(step=0.0)
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return GeminiClient(
        client=http_client,
        base_url="http://127.0.0.1:8080",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        requests_per_minute=requests_per_minute,
        max_retries=max_retries,
        clock=clock,
        sleeper=recorded_sleeps.append,
    )


def gemini_json_response(text: str) -> httpx.Response:
    body = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    return httpx.Response(200, json=body)


def test_gemini_query_rewriter_handles_quotes_truncation_empty_and_duplicates() -> None:
    responses = iter(
        [
            gemini_json_response('  "bitcoin halving cycle"  '),
            gemini_json_response("   "),
            gemini_json_response("Bitcoin   HALVING"),
            gemini_json_response(" ".join(["token"] * 150)),
        ]
    )
    client = make_gemini_client(lambda request: next(responses))
    rewriter = GeminiQueryRewriter(client)

    assert rewriter.mode is RewriteMode.LLM
    assert rewriter.rewrite("btc halving", ["btc halving"]) == "bitcoin halving cycle"
    assert rewriter.rewrite("btc halving", ["btc halving"]) is None
    assert rewriter.rewrite("btc halving", ["bitcoin halving"]) is None
    truncated = rewriter.rewrite("long query", ["long query"])
    assert truncated is not None
    assert len(truncated) <= 500
    assert not truncated.endswith(" ")


def test_gemini_client_retries_rate_limit_and_classifies_fatal_and_size_errors() -> (
    None
):
    with pytest.raises(GeminiError) as blank_error:
        GeminiClient(
            client=httpx.Client(
                transport=httpx.MockTransport(lambda req: httpx.Response(200))
            ),
            base_url="http://127.0.0.1:8080",
            api_key="   ",
            model="gemini-3.5-flash-lite",
            requests_per_minute=60,
            max_retries=0,
        )
    assert blank_error.value.kind is GeminiErrorKind.AUTH
    assert blank_error.value.fatal is True

    attempts = {"count": 0}
    sleeps: list[float] = []

    def retry_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"retry-after": "3"}, json={})
        return gemini_json_response("retried query")

    retrying_client = make_gemini_client(retry_handler, max_retries=1, sleeps=sleeps)
    assert retrying_client.generate("sys", ["part"], 64) == "retried query"
    assert attempts["count"] == 2
    assert 3.0 in sleeps

    quota_client = make_gemini_client(
        lambda req: httpx.Response(429, text="GenerateRequestsPerDayPerProject"),
        max_retries=2,
    )
    with pytest.raises(GeminiError) as quota_error:
        quota_client.generate("sys", ["part"], 64)
    assert quota_error.value.kind is GeminiErrorKind.QUOTA_EXHAUSTED
    assert quota_error.value.fatal is True

    oversized_client = make_gemini_client(
        lambda req: httpx.Response(
            200, headers={"content-length": str(MAX_RESPONSE_BYTES + 1)}, content=b"{}"
        ),
        max_retries=0,
    )
    with pytest.raises(GeminiError) as size_error:
        oversized_client.generate("sys", ["part"], 64)
    assert size_error.value.kind is GeminiErrorKind.MALFORMED


def test_normalize_query_and_cache_key_stability_and_sensitivity() -> None:
    assert normalize_query("  ＢＴＣ\u00a0 Halving\n\t2026 ") == "btc halving 2026"

    as_of_one = utc_time(2026, 7, 1)
    as_of_two = utc_time(2026, 7, 5)
    visibility = Visibility(document_count=4, latest_written_at=utc_time(2026, 6, 20))
    base_scope = CacheScope(
        index_version=1,
        visibility=visibility,
        top_k=5,
        score_threshold=0.3,
        reranker_name="reranker-a",
    )
    filters_a = SearchFilters(
        as_of=as_of_one, doc_types=("research", "thesis"), asset="BTC"
    )
    filters_b = SearchFilters(
        as_of=as_of_two, doc_types=("thesis", "research"), asset="BTC"
    )

    base_key = cache_key("btc halving", filters_a, base_scope)
    assert len(base_key) == 32
    assert cache_key("btc halving", filters_b, base_scope) == base_key

    assert cache_key("eth staking", filters_a, base_scope) != base_key
    assert (
        cache_key(
            "btc halving",
            SearchFilters(as_of=as_of_one, doc_types=("thesis",), asset="BTC"),
            base_scope,
        )
        != base_key
    )
    assert (
        cache_key(
            "btc halving",
            SearchFilters(
                as_of=as_of_one, doc_types=("research", "thesis"), asset="ETH"
            ),
            base_scope,
        )
        != base_key
    )
    assert (
        cache_key(
            "btc halving",
            filters_a,
            CacheScope(
                index_version=2,
                visibility=visibility,
                top_k=5,
                score_threshold=0.3,
                reranker_name="reranker-a",
            ),
        )
        != base_key
    )
    assert (
        cache_key(
            "btc halving",
            filters_a,
            CacheScope(
                index_version=1,
                visibility=Visibility(
                    document_count=5, latest_written_at=utc_time(2026, 6, 20)
                ),
                top_k=5,
                score_threshold=0.3,
                reranker_name="reranker-a",
            ),
        )
        != base_key
    )
    assert (
        cache_key(
            "btc halving",
            filters_a,
            CacheScope(
                index_version=1,
                visibility=Visibility(
                    document_count=4, latest_written_at=utc_time(2026, 6, 21)
                ),
                top_k=5,
                score_threshold=0.3,
                reranker_name="reranker-a",
            ),
        )
        != base_key
    )
    assert (
        cache_key(
            "btc halving",
            filters_a,
            CacheScope(
                index_version=1,
                visibility=visibility,
                top_k=3,
                score_threshold=0.3,
                reranker_name="reranker-a",
            ),
        )
        != base_key
    )
    assert (
        cache_key(
            "btc halving",
            filters_a,
            CacheScope(
                index_version=1,
                visibility=visibility,
                top_k=5,
                score_threshold=0.4,
                reranker_name="reranker-a",
            ),
        )
        != base_key
    )
    assert (
        cache_key(
            "btc halving",
            filters_a,
            CacheScope(
                index_version=1,
                visibility=visibility,
                top_k=5,
                score_threshold=0.3,
                reranker_name="reranker-b",
            ),
        )
        != base_key
    )


def test_query_settings_from_environment_defaults_overrides_validation_and_repr() -> (
    None
):
    defaults = QuerySettings.from_environment({})
    assert defaults.database_url == ""
    assert defaults.gemini_api_key == ""
    assert defaults.gemini_base_url == DEFAULT_GEMINI_BASE_URL
    assert defaults.rewrite_model == DEFAULT_CONTEXT_MODEL
    assert defaults.billing_tier is BillingTier.FREE
    assert defaults.database_class is DatabaseClass.REAL
    assert defaults.reranker_name == DEFAULT_RERANKER_NAME
    assert defaults.reranker_revision == DEFAULT_RERANKER_REVISION
    assert defaults.rerank_max_tokens == DEFAULT_RERANK_MAX_TOKENS
    assert defaults.rerank_batch_size == DEFAULT_RERANK_BATCH_SIZE
    assert defaults.candidate_count == DEFAULT_CANDIDATE_COUNT
    assert defaults.widened_candidate_count == DEFAULT_WIDENED_CANDIDATE_COUNT
    assert defaults.score_threshold == pytest.approx(DEFAULT_SCORE_THRESHOLD)
    assert defaults.rrf_k == DEFAULT_RRF_K
    assert defaults.llm_max_retries == DEFAULT_REWRITE_MAX_RETRIES
    assert defaults.trace_retention_days == DEFAULT_TRACE_RETENTION_DAYS

    custom = QuerySettings.from_environment(
        {
            "ML_DATABASE_URL": "postgresql://secret_user:secret_pass@127.0.0.1:5433/db",
            "GEMINI_API_KEY": "super-secret-api-key",
            "GEMINI_BASE_URL": "http://127.0.0.1:9000",
            "RAG_REWRITE_MODEL": "gemini-3.5-flash",
            "RAG_LLM_BILLING_TIER": "paid",
            "RAG_DATABASE_CLASS": "demo",
            "RAG_RERANKER_MODEL": "custom/reranker",
            "RAG_RERANKER_REVISION": "abc123",
            "RAG_RERANK_MAX_TOKENS": "256",
            "RAG_RERANK_BATCH_SIZE": "4",
            "RAG_CANDIDATES": "12",
            "RAG_WIDENED_CANDIDATES": "24",
            "RAG_SCORE_THRESHOLD": "0.45",
            "RAG_RRF_K": "50",
            "RAG_LLM_REQUESTS_PER_MINUTE": "20",
            "RAG_REWRITE_MAX_RETRIES": "0",
            "RAG_TRACE_RETENTION_DAYS": "30",
        }
    )
    assert custom.billing_tier is BillingTier.PAID
    assert custom.database_class is DatabaseClass.DEMO
    assert custom.candidate_count == 12
    assert custom.widened_candidate_count == 24
    assert custom.score_threshold == pytest.approx(0.45)
    assert custom.llm_max_retries == 0
    assert custom.trace_retention_days == 30
    rendered = repr(custom)
    assert "secret_pass" not in rendered
    assert "super-secret-api-key" not in rendered

    invalid_envs = [
        {"RAG_CANDIDATES": "abc"},
        {"RAG_CANDIDATES": "0"},
        {"RAG_CANDIDATES": "50", "RAG_WIDENED_CANDIDATES": "40"},
        {"RAG_WIDENED_CANDIDATES": "101"},
        {"RAG_SCORE_THRESHOLD": "0"},
        {"RAG_SCORE_THRESHOLD": "1"},
        {"RAG_SCORE_THRESHOLD": "-0.1"},
        {"RAG_SCORE_THRESHOLD": "nan"},
        {"RAG_SCORE_THRESHOLD": "inf"},
        {"RAG_REWRITE_MAX_RETRIES": "-1"},
        {"RAG_REWRITE_MODEL": "INVALID MODEL"},
        {"GEMINI_BASE_URL": "http://example.com"},
        {"RAG_LLM_BILLING_TIER": "enterprise"},
        {"RAG_DATABASE_CLASS": "staging"},
    ]
    for env in invalid_envs:
        with pytest.raises(ConfigurationError):
            QuerySettings.from_environment(env)


def test_cross_encoder_reranker_validates_empty_count_and_score_range() -> None:
    class StubArray:
        def __init__(self, values: list[float]) -> None:
            self._values = values

        def tolist(self) -> list[float]:
            return list(self._values)

    class StubModel:
        def __init__(self, values: list[float]) -> None:
            self._values = values
            self.called = False

        def predict(self, pairs, **kwargs) -> StubArray:
            self.called = True
            return StubArray(self._values)

    def make_reranker_with_output(
        values: list[float],
    ) -> tuple[CrossEncoderReranker, StubModel]:
        from threading import Lock

        instance = object.__new__(CrossEncoderReranker)
        stub = StubModel(values)
        instance._model = stub
        instance._model_name = "stub/reranker"
        instance._batch_size = 4
        instance._lock = Lock()
        return instance, stub

    empty_reranker, empty_model = make_reranker_with_output([])
    assert empty_reranker.score("q", []) == []
    assert empty_model.called is False

    valid_reranker, _ = make_reranker_with_output([0.0, 1.0])
    assert valid_reranker.score("q", ["a", "b"]) == [0.0, 1.0]

    wrong_count, _ = make_reranker_with_output([0.5])
    with pytest.raises(RerankError):
        wrong_count.score("q", ["a", "b"])

    out_of_range, _ = make_reranker_with_output([1.01])
    with pytest.raises(RerankError):
        out_of_range.score("q", ["a"])

    nan_score, _ = make_reranker_with_output([float("nan")])
    with pytest.raises(RerankError):
        nan_score.score("q", ["a"])


def test_rag_search_endpoint_health_validation_errors_and_response_shape() -> None:
    settings = WorkerSettings()
    app_without_search = create_app(settings, lambda cfg: FakeEmbedder())
    with TestClient(app_without_search) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["rag_search"] is False

        unavailable = client.post(
            "/rag/search",
            json={"query": "halving", "as_of": "2026-07-01T00:00:00Z"},
        )
        assert unavailable.status_code == 503

    candidate = make_candidate(title="BTC Thesis", written_at=utc_time(2026, 6, 1))
    search_store = FakeSearchStore(versions=(3, 3), batches=([candidate],))
    app_with_search = create_app(
        settings,
        lambda cfg: FakeEmbedder(),
        lambda embedder: SearchService(
            settings=QuerySettings(score_threshold=0.3),
            embedder=embedder,
            reranker=FakeReranker(scores_by_call=([0.91],)),
            rewriter=RelaxingRewriter(),
            stores_factory=make_stores_factory(
                search_store, FakeQueryCache(), FakeTraceStore()
            ),
            clock=SteppingClock(),
        ),
    )

    with TestClient(app_with_search) as client:
        assert client.get("/health").json()["rag_search"] is True

        ok_response = client.post(
            "/rag/search",
            json={
                "query": "  halving supply  ",
                "as_of": "2026-07-01T00:00:00+00:00",
                "doc_types": ["thesis", "thesis", "journal"],
                "asset": " btc ",
                "top_k": 3,
            },
        )
        assert ok_response.status_code == 200
        body = ok_response.json()
        assert body["status"] == "ok"
        assert body["cached"] is False
        assert body["index_version"] == 3
        assert body["attempts"] == 1
        assert body["queries"] == ["halving supply"]
        assert body["suggestion"] is None
        assert len(body["chunks"]) == 1
        assert body["chunks"][0]["title"] == "BTC Thesis"
        assert body["chunks"][0]["score"] == pytest.approx(0.91)
        assert search_store.search_calls[0][1].doc_types == ("journal", "thesis")
        assert search_store.search_calls[0][1].asset == "BTC"

        invalid_payloads = [
            {"query": "", "as_of": "2026-07-01T00:00:00Z"},
            {"query": "   ", "as_of": "2026-07-01T00:00:00Z"},
            {"query": "bad\x00query", "as_of": "2026-07-01T00:00:00Z"},
            {"query": "x" * 501, "as_of": "2026-07-01T00:00:00Z"},
            {"query": "halving", "as_of": "2026-07-01T00:00:00"},
            {
                "query": "halving",
                "as_of": "2026-07-01T00:00:00Z",
                "doc_types": ["unknown"],
            },
            {
                "query": "halving",
                "as_of": "2026-07-01T00:00:00Z",
                "asset": "BTC ETH",
            },
            {
                "query": "halving",
                "as_of": "2026-07-01T00:00:00Z",
                "asset": "BTC\x00",
            },
            {"query": "halving", "as_of": "2026-07-01T00:00:00Z", "top_k": 0},
            {"query": "halving", "as_of": "2026-07-01T00:00:00Z", "top_k": 11},
            {
                "query": "halving",
                "as_of": "2026-07-01T00:00:00Z",
                "extra_field": True,
            },
        ]
        for payload in invalid_payloads:
            rejected = client.post("/rag/search", json=payload)
            assert rejected.status_code == 422, payload

    for error_kind in ("store", "model"):
        failing_app = create_app(
            settings,
            lambda cfg, kind=error_kind: FakeEmbedder(
                fail_with=EmbeddingError("boom") if kind == "model" else None
            ),
            lambda embedder, kind=error_kind: SearchService(
                settings=QuerySettings(),
                embedder=embedder,
                reranker=FakeReranker(),
                rewriter=RelaxingRewriter(),
                stores_factory=make_stores_factory(
                    FakeSearchStore(
                        fail_search=SearchStoreError("db down")
                        if kind == "store"
                        else None
                    ),
                    FakeQueryCache(),
                    FakeTraceStore(),
                ),
            ),
        )
        with TestClient(failing_app) as failing_client:
            failed = failing_client.post(
                "/rag/search",
                json={"query": "halving", "as_of": "2026-07-01T00:00:00Z"},
            )
            assert failed.status_code == 503


def database_test_url() -> str | None:
    url = os.environ.get("ML_TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if url:
        return url
    if os.environ.get("REQUIRE_DB") == "1" or os.environ.get("CI"):
        pytest.fail(
            "ML_TEST_DATABASE_URL or DATABASE_URL must be set when REQUIRE_DB=1"
        )
    return None


@contextmanager
def temporary_rag_database() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    admin_url = database_test_url()
    if admin_url is None:
        pytest.skip("database URL is not configured")
    database_name = f"rag_query_test_{uuid.uuid4().hex[:16]}"
    with psycopg.connect(admin_url, autocommit=True) as admin_connection:
        admin_connection.execute(f'CREATE DATABASE "{database_name}"')
    try:
        connection_info = psycopg.conninfo.conninfo_to_dict(admin_url)
        connection_info["dbname"] = database_name
        test_url = psycopg.conninfo.make_conninfo(**connection_info)
        with psycopg.connect(test_url, autocommit=True) as connection:
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
            connection.execute((MIGRATIONS_DIR / "0012_rag.sql").read_text("utf-8"))
            connection.execute(
                (MIGRATIONS_DIR / "0013_rag_query.sql").read_text("utf-8")
            )
            yield connection
    finally:
        with psycopg.connect(admin_url, autocommit=True) as admin_connection:
            admin_connection.execute(
                f'DROP DATABASE IF EXISTS "{database_name}" WITH (FORCE)'
            )


def insert_document_with_chunk(
    connection: psycopg.Connection[tuple[object, ...]],
    source_path: str,
    title: str,
    doc_type: str,
    asset: str | None,
    written_at: datetime,
    section: str,
    content: str,
    context_prefix: str | None,
    embedding: Sequence[float],
    index_version: int = 1,
) -> tuple[uuid.UUID, uuid.UUID]:
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    connection.execute(
        """
        INSERT INTO rag_documents (
          doc_id, source_path, title, doc_type, asset, written_at,
          content_hash, pipeline_signature, chunk_count, index_version
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 1, %s)
        """,
        (
            doc_id,
            source_path,
            title,
            doc_type,
            asset,
            written_at,
            b"\x01" * 32,
            b"\x02" * 32,
            index_version,
        ),
    )
    connection.execute(
        """
        INSERT INTO rag_chunks (
          chunk_id, doc_id, ord, section, content, context_prefix, embedding
        )
        VALUES (%s, %s, 0, %s, %s, %s, %s::vector)
        """,
        (
            chunk_id,
            doc_id,
            section,
            content,
            context_prefix,
            vector_literal(embedding),
        ),
    )
    return doc_id, chunk_id


def test_postgres_search_store_anti_lookahead_filters_special_bm25_and_rrf() -> None:
    with temporary_rag_database() as connection:
        connection.execute("UPDATE rag_index_state SET version = 3 WHERE singleton")
        t_boundary = utc_time(2026, 6, 15, 12, 0)
        t_earlier = utc_time(2026, 6, 10, 12, 0)
        t_future = utc_time(2026, 6, 15, 12, 1)

        _, both_chunk = insert_document_with_chunk(
            connection,
            source_path="thesis/btc.md",
            title="Bitcoin Supply Thesis",
            doc_type="thesis",
            asset="BTC",
            written_at=t_boundary,
            section="Halving",
            content="Bitcoin halving reduces block issuance and liquidity.",
            context_prefix="BTC thesis on halving supply.",
            embedding=unit_vector(0),
            index_version=3,
        )
        _, semantic_only_chunk = insert_document_with_chunk(
            connection,
            source_path="research/macro.md",
            title="Macro Liquidity",
            doc_type="research",
            asset="ETH",
            written_at=t_earlier,
            section="Rates",
            content="Central bank reserves and treasury bills.",
            context_prefix="Macro research note.",
            embedding=unit_vector(0),
            index_version=3,
        )
        _, future_chunk = insert_document_with_chunk(
            connection,
            source_path="thesis/btc-future.md",
            title="Future Bitcoin Note",
            doc_type="thesis",
            asset="BTC",
            written_at=t_future,
            section="Halving",
            content="Bitcoin halving future note that must never appear.",
            context_prefix="Future BTC note.",
            embedding=unit_vector(0),
            index_version=3,
        )

        store = PostgresSearchStore(connection)
        assert store.index_version() == 3

        visibility = store.visibility(t_boundary)
        assert visibility.document_count == 2
        assert visibility.latest_written_at == t_boundary

        rrf_results = store.hybrid_search(
            unit_vector(0),
            "Bitcoin halving",
            SearchFilters(as_of=t_boundary),
            limit=10,
            rrf_k=60,
        )
        returned_ids = [item.chunk_id for item in rrf_results]
        assert future_chunk not in returned_ids
        assert both_chunk in returned_ids
        assert semantic_only_chunk in returned_ids
        assert returned_ids[0] == both_chunk
        assert rrf_results[0].fusion_score > rrf_results[1].fusion_score

        filtered_filters = SearchFilters(
            as_of=t_boundary, doc_types=("research",), asset="ETH"
        )
        filtered = store.hybrid_search(
            unit_vector(0),
            "Bitcoin halving",
            filtered_filters,
            limit=10,
            rrf_k=60,
        )
        assert [item.chunk_id for item in filtered] == [semantic_only_chunk]

        relaxed = store.hybrid_search(
            unit_vector(0),
            "Bitcoin halving",
            filtered_filters.relaxed(),
            limit=10,
            rrf_k=60,
        )
        relaxed_ids = [item.chunk_id for item in relaxed]
        assert both_chunk in relaxed_ids
        assert semantic_only_chunk in relaxed_ids
        assert future_chunk not in relaxed_ids

        special_query_results = store.hybrid_search(
            unit_vector(0),
            '"halving": (BTC AND ETH) * ^ \\ [test]',
            SearchFilters(as_of=t_boundary),
            limit=10,
            rrf_k=60,
        )
        assert both_chunk in [item.chunk_id for item in special_query_results]


def test_postgres_query_cache_and_trace_store_round_trip_and_retention() -> None:
    with temporary_rag_database() as connection:
        cache = PostgresQueryCache(connection)
        key_old = b"\x11" * 32
        key_new = b"\x22" * 32

        assert cache.get(key_old, 1) is None
        cache.put(key_old, 1, {"attempts": 1, "best_score": 0.9, "chunks": []})
        hit_one = cache.get(key_old, 1)
        hit_two = cache.get(key_old, 1)
        assert hit_one == {"attempts": 1, "best_score": 0.9, "chunks": []}
        assert hit_two == hit_one
        assert cache.get(key_old, 2) is None

        row = connection.execute(
            "SELECT hit_count, last_hit_at FROM rag_query_cache WHERE cache_key = %s",
            (key_old,),
        ).fetchone()
        assert row is not None
        assert row[0] == 2
        assert row[1] is not None

        cache.put(key_new, 2, {"attempts": 1, "best_score": 0.8, "chunks": []})
        remaining_keys = [
            item[0]
            for item in connection.execute(
                "SELECT cache_key FROM rag_query_cache"
            ).fetchall()
        ]
        assert remaining_keys == [key_new]

        expired_id = uuid.uuid4()
        connection.execute(
            """
            INSERT INTO rag_traces (
              trace_id, created_at, cache_key, index_version, status, cached,
              attempts, rewrite_mode, chunk_count, top_score, total_ms, stages
            )
            VALUES (%s, %s, %s, 1, 'ok', false, 1, 'none', 1, 0.5, 10, '[]'::jsonb)
            """,
            (
                expired_id,
                datetime.now(UTC) - timedelta(days=40),
                key_old,
            ),
        )

        trace_store = PostgresTraceStore(connection, retention_days=30)
        trace_store.record(
            TraceRecord(
                cache_key=key_new,
                index_version=2,
                status=TraceStatus.OK,
                cached=False,
                attempts=1,
                rewrite_mode=RewriteMode.NONE,
                chunk_count=1,
                top_score=0.8,
                total_ms=15,
                stages=[{"step": "retrieve", "attempt": 1}],
            )
        )
        trace_rows = connection.execute(
            "SELECT trace_id, cache_key, status FROM rag_traces"
        ).fetchall()
        assert len(trace_rows) == 1
        assert trace_rows[0][0] != expired_id
        assert trace_rows[0][1] == key_new
        assert trace_rows[0][2] == "ok"


def test_migration_0013_enforces_table_constraints() -> None:
    with temporary_rag_database() as connection:
        valid_key = b"\xaa" * 32
        invalid_cache_statements = [
            (
                "INSERT INTO rag_query_cache (cache_key, index_version, result) VALUES (%s, 1, '{}'::jsonb)",
                (b"\xaa" * 31,),
            ),
            (
                "INSERT INTO rag_query_cache (cache_key, index_version, result) VALUES (%s, -1, '{}'::jsonb)",
                (valid_key,),
            ),
            (
                "INSERT INTO rag_query_cache (cache_key, index_version, result) VALUES (%s, 1, '[]'::jsonb)",
                (valid_key,),
            ),
            (
                "INSERT INTO rag_query_cache (cache_key, index_version, result, hit_count) VALUES (%s, 1, '{}'::jsonb, -1)",
                (valid_key,),
            ),
        ]
        for sql, params in invalid_cache_statements:
            with pytest.raises(psycopg.errors.CheckViolation):
                connection.execute(sql, params)

        base_trace = (
            uuid.uuid4(),
            valid_key,
            1,
            "ok",
            False,
            1,
            "none",
            1,
            0.5,
            10,
            json.dumps([]),
        )
        invalid_trace_mutations = [
            (1, b"\xaa" * 16),
            (2, -1),
            (3, "unknown"),
            (5, -1),
            (5, 4),
            (6, "invalid"),
            (7, -1),
            (7, 51),
            (8, -0.01),
            (8, 1.01),
            (9, -1),
            (10, json.dumps({})),
        ]
        for index, bad_value in invalid_trace_mutations:
            values = list(base_trace)
            values[0] = uuid.uuid4()
            values[index] = bad_value
            with pytest.raises(psycopg.errors.CheckViolation):
                connection.execute(
                    """
                    INSERT INTO rag_traces (
                      trace_id, cache_key, index_version, status, cached, attempts,
                      rewrite_mode, chunk_count, top_score, total_ms, stages
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    """,
                    tuple(values),
                )
