import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

from ml_worker.config import QuerySettings
from ml_worker.embedding import Embedder
from ml_worker.rag.agent import (
    MIN_GOOD_CHUNKS,
    QueryStores,
    SearchRequest,
    SearchService,
    SearchStatus,
)
from ml_worker.rag.reranker import Reranker
from ml_worker.rag.retrieval import Candidate, SearchFilters
from ml_worker.rag.rewrite import QueryRewriter
from ml_worker.rag.traces import RewriteMode, TraceRecord
from rag_eval.dataset import Evidence, Question, evidence_matches
from rag_eval.variants import EvalSearchStore, IndexedChunk, Variant

RANKED_LIMIT = 10
ANSWER_TOP_K = 5

Clock = Callable[[], float]


@dataclass(frozen=True)
class RankedChunk:
    chunk_id: str
    title: str
    source_path: str
    doc_type: str
    written_at: str
    section: str
    content: str
    score: float
    evidence: tuple[int, ...]
    lookahead: bool

    def to_json(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "title": self.title,
            "source_path": self.source_path,
            "doc_type": self.doc_type,
            "written_at": self.written_at,
            "section": self.section,
            "content": self.content,
            "score": self.score,
            "evidence": list(self.evidence),
            "lookahead": self.lookahead,
        }


@dataclass(frozen=True)
class RetrievalRecord:
    question_id: str
    variant: str
    status: str | None
    attempts: int
    rewrite_mode: str
    ranked: tuple[RankedChunk, ...]
    candidate_scores: tuple[float, ...]
    timings: Mapping[str, int]

    def to_json(self) -> dict[str, object]:
        return {
            "question_id": self.question_id,
            "variant": self.variant,
            "status": self.status,
            "attempts": self.attempts,
            "rewrite_mode": self.rewrite_mode,
            "ranked": [chunk.to_json() for chunk in self.ranked],
            "candidate_scores": list(self.candidate_scores),
            "timings": dict(self.timings),
        }


class NullQueryCache:
    def get(self, key: bytes, index_version: int) -> Mapping[str, object] | None:
        return None

    def put(self, key: bytes, index_version: int, result: Mapping[str, object]) -> None:
        return None


@dataclass
class CollectingTraceStore:
    traces: list[TraceRecord] = field(default_factory=list)

    def record(self, trace: TraceRecord) -> None:
        self.traces.append(trace)


def missing_labels(
    questions: Sequence[Question], chunks: Sequence[IndexedChunk]
) -> list[str]:
    missing: list[str] = []
    for question in questions:
        for index, evidence in enumerate(question.evidence):
            if not any(
                evidence_matches(evidence, chunk.source_path, chunk.content)
                for chunk in chunks
            ):
                missing.append(f"{question.question_id} evidence[{index}]")
    return missing


class RetrievalRunner:
    def __init__(
        self,
        settings: QuerySettings,
        embedder: Embedder,
        reranker: Reranker,
        rewriter: QueryRewriter,
        clock: Clock = time.perf_counter,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._reranker = reranker
        self._rewriter = rewriter
        self._clock = clock

    def run(
        self, variant: Variant, question: Question, store: EvalSearchStore
    ) -> RetrievalRecord:
        if variant.agent:
            return self._run_agent(variant, question, store)
        return self._run_single(variant, question, store)

    def _run_single(
        self, variant: Variant, question: Question, store: EvalSearchStore
    ) -> RetrievalRecord:
        started = self._clock()
        vector = self._embedder.embed([question.question])[0]
        embedded = self._clock()
        candidates = store.hybrid_search(
            vector,
            question.question,
            _filters(question),
            self._settings.candidate_count,
            self._settings.rrf_k,
        )
        searched = self._clock()
        if variant.rerank:
            scores = self._reranker.score(
                question.question, [candidate.rerank_text() for candidate in candidates]
            )
        else:
            scores = [candidate.fusion_score for candidate in candidates]
        reranked = self._clock()
        order = sorted(
            range(len(candidates)),
            key=lambda index: (-scores[index], str(candidates[index].chunk_id)),
        )
        ranked = tuple(
            _ranked(candidates[index], scores[index], question)
            for index in order[:RANKED_LIMIT]
        )
        status = None
        if variant.rerank:
            passing = sum(
                1 for score in scores if score >= self._settings.score_threshold
            )
            status = (
                SearchStatus.OK
                if passing >= MIN_GOOD_CHUNKS
                else SearchStatus.INSUFFICIENT
            ).value
        return RetrievalRecord(
            question_id=question.question_id,
            variant=variant.key,
            status=status,
            attempts=1,
            rewrite_mode=RewriteMode.NONE.value,
            ranked=ranked,
            candidate_scores=tuple(scores) if variant.rerank else (),
            timings={
                "embed_ms": _milliseconds(embedded - started),
                "search_ms": _milliseconds(searched - embedded),
                "rerank_ms": _milliseconds(reranked - searched),
                "total_ms": _milliseconds(reranked - started),
            },
        )

    def _run_agent(
        self, variant: Variant, question: Question, store: EvalSearchStore
    ) -> RetrievalRecord:
        traces = CollectingTraceStore()

        @contextmanager
        def stores() -> Iterator[QueryStores]:
            yield QueryStores(search=store, cache=NullQueryCache(), traces=traces)

        service = SearchService(
            settings=self._settings,
            embedder=self._embedder,
            reranker=self._reranker,
            rewriter=self._rewriter,
            stores_factory=stores,
            clock=self._clock,
        )
        outcome = service.search(
            SearchRequest(
                query=question.question,
                filters=_filters(question),
                top_k=ANSWER_TOP_K,
            )
        )
        trace = traces.traces[-1]
        ranked = tuple(
            RankedChunk(
                chunk_id=str(chunk.chunk_id),
                title=chunk.title,
                source_path=chunk.source_path,
                doc_type=chunk.doc_type,
                written_at=chunk.written_at.isoformat(),
                section=chunk.section,
                content=chunk.content,
                score=chunk.score,
                evidence=_matched(question.evidence, chunk.source_path, chunk.content),
                lookahead=chunk.written_at > question.as_of,
            )
            for chunk in outcome.chunks
        )
        return RetrievalRecord(
            question_id=question.question_id,
            variant=variant.key,
            status=outcome.status.value,
            attempts=outcome.attempts,
            rewrite_mode=trace.rewrite_mode.value,
            ranked=ranked,
            candidate_scores=(),
            timings=_stage_timings(trace),
        )


def _filters(question: Question) -> SearchFilters:
    return SearchFilters(
        as_of=question.as_of, doc_types=question.doc_types, asset=question.asset
    )


def _ranked(candidate: Candidate, score: float, question: Question) -> RankedChunk:
    return RankedChunk(
        chunk_id=str(candidate.chunk_id),
        title=candidate.title,
        source_path=candidate.source_path,
        doc_type=candidate.doc_type,
        written_at=candidate.written_at.isoformat(),
        section=candidate.section,
        content=candidate.content,
        score=score,
        evidence=_matched(question.evidence, candidate.source_path, candidate.content),
        lookahead=candidate.written_at > question.as_of,
    )


def _matched(
    evidence: Sequence[Evidence], source_path: str, content: str
) -> tuple[int, ...]:
    return tuple(
        index
        for index, item in enumerate(evidence)
        if evidence_matches(item, source_path, content)
    )


def _stage_timings(trace: TraceRecord) -> dict[str, int]:
    totals = {"embed_ms": 0, "search_ms": 0, "rerank_ms": 0, "rewrite_ms": 0}
    for stage in trace.stages:
        for name in totals:
            value = stage.get(name)
            if isinstance(value, int):
                totals[name] += value
    totals["total_ms"] = trace.total_ms
    return totals


def _milliseconds(seconds: float) -> int:
    return max(0, round(seconds * 1000))


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]
