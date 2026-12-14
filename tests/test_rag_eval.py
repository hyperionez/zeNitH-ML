from __future__ import annotations

import json
import math
import os
import re
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import psycopg
import pytest

from ml_worker.config import ConfigurationError, QuerySettings
from ml_worker.rag.gemini import GeminiClient, GeminiError, GeminiErrorKind
from ml_worker.rag.retrieval import Candidate, SearchFilters, Visibility
from ml_worker.rag.rewrite import RelaxingRewriter
from ml_worker.rag.store import vector_literal
from ml_worker.rag.traces import RewriteMode
from rag_eval import __main__ as eval_main
from rag_eval.answers import (
    ANSWER_PROMPT_VERSION,
    CLOSEST_NOTE,
    JUDGE_PROMPT_VERSION,
    NO_NOTES,
    AnswerJudge,
    AnswerMode,
    Passage,
    parse_verdict,
)
from rag_eval.dataset import (
    MAX_QUESTION_CHARACTERS,
    MAX_QUOTE_CHARACTERS,
    MIN_QUOTE_CHARACTERS,
    Category,
    CorpusDocument,
    DatasetError,
    Evidence,
    Question,
    evidence_matches,
    load_dataset,
    normalize_text,
    write_corpus,
)
from rag_eval.metrics import (
    THRESHOLD_GRID,
    ScoredRecord,
    calibrate,
    percentile,
    recall_at,
    reciprocal_rank,
    status_correct,
    threshold_point,
    variant_metrics,
)
from rag_eval.report import (
    ReportError,
    answer_summary,
    evaluate,
    read_json_object,
    read_jsonl,
    scored_records,
)
from rag_eval.runner import (
    RANKED_LIMIT,
    RetrievalRunner,
    missing_labels,
)
from rag_eval.settings import (
    DEFAULT_ANSWER_REQUESTS_PER_MINUTE,
    DEFAULT_JUDGE_MODEL,
    EvalSettings,
)
from rag_eval.variants import (
    VARIANTS_BY_KEY,
    EvalSearchStore,
    IndexedChunk,
    IndexKind,
    Retrieval,
    search_sql,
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


def write_jsonl(path: Path, rows: Sequence[object]) -> None:
    lines = [
        row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)
        for row in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def sample_corpus_rows() -> list[dict[str, object]]:
    return [
        {
            "source_path": "thesis/btc.md",
            "title": "Bitcoin Halving Thesis",
            "doc_type": "thesis",
            "asset": "BTC",
            "written_at": "2026-03-01",
            "body": "Bitcoin halving cuts newly issued block supply in half every four years.",
            "sources": ["public"],
        },
        {
            "source_path": "journal/eth-staking.md",
            "title": "Ethereum Staking Notes",
            "doc_type": "journal",
            "asset": "ETH",
            "written_at": "2026-04-10",
            "body": "Validator staking yield compresses as total staked ETH increases.",
            "sources": [],
        },
        {
            "source_path": "research/future-note.md",
            "title": "Late Macro Note",
            "doc_type": "research",
            "asset": "BTC",
            "written_at": "2026-09-01",
            "body": "Late macro update published after the evaluation cutoff date.",
            "sources": [],
        },
    ]


def sample_question_rows() -> list[dict[str, object]]:
    return [
        {
            "id": "q1",
            "question": "How does halving affect Bitcoin issuance?",
            "as_of": "2026-06-01T00:00:00Z",
            "doc_types": ["thesis", "thesis"],
            "asset": "btc",
            "category": "single_fact",
            "evidence": [
                {
                    "source_path": "thesis/btc.md",
                    "quote": "halving cuts newly issued block supply",
                }
            ],
            "reference_answer": "Halving cuts newly issued block supply in half.",
        },
        {
            "id": "q2",
            "question": "What is my target price for Solana in 2028?",
            "as_of": "2026-06-01T00:00:00Z",
            "doc_types": [],
            "asset": None,
            "category": "unanswerable",
            "evidence": [],
            "reference_answer": "No note covers a 2028 Solana target price.",
        },
    ]


def make_question(
    question_id: str = "q1",
    question: str = "How does halving work?",
    as_of: datetime | None = None,
    doc_types: tuple[str, ...] = (),
    asset: str | None = None,
    category: Category = Category.SINGLE_FACT,
    evidence: tuple[Evidence, ...] | None = None,
    reference_answer: str = "Halving cuts new supply.",
) -> Question:
    resolved_evidence = (
        (Evidence("thesis/btc.md", "halving cuts new supply"),)
        if evidence is None and category is not Category.UNANSWERABLE
        else (evidence or ())
    )
    return Question(
        question_id=question_id,
        question=question,
        as_of=as_of or utc_time(2026, 6, 1),
        doc_types=doc_types,
        asset=asset,
        category=category,
        evidence=resolved_evidence,
        reference_answer=reference_answer,
    )


def make_candidate(
    chunk_uuid: uuid.UUID | None = None,
    doc_uuid: uuid.UUID | None = None,
    title: str = "Bitcoin Halving Thesis",
    source_path: str = "thesis/btc.md",
    doc_type: str = "thesis",
    asset: str | None = "BTC",
    written_at: datetime | None = None,
    section: str = "Supply",
    content: str = "Bitcoin halving cuts new supply every cycle.",
    context_prefix: str | None = "BTC thesis note.",
    fusion_score: float = 0.03,
) -> Candidate:
    return Candidate(
        chunk_id=chunk_uuid or uuid.uuid4(),
        doc_id=doc_uuid or uuid.uuid4(),
        title=title,
        source_path=source_path,
        doc_type=doc_type,
        asset=asset,
        written_at=written_at or utc_time(2026, 3, 1),
        section=section,
        content=content,
        context_prefix=context_prefix,
        fusion_score=fusion_score,
    )


class SteppingClock:
    def __init__(self, step: float = 0.01) -> None:
        self.current = 0.0
        self.step = step

    def __call__(self) -> float:
        value = self.current
        self.current += self.step
        return value


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return "fake/bge-m3"

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIMENSION

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [unit_vector(0) for _ in texts]


class FakeReranker:
    def __init__(
        self,
        scores_by_call: Sequence[Sequence[float]] = (),
        model_name: str = "fake/rr",
    ) -> None:
        self._scores_by_call = [list(row) for row in scores_by_call]
        self._model_name = model_name
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        index = len(self.calls)
        self.calls.append((query, list(passages)))
        if not passages:
            return []
        if index < len(self._scores_by_call):
            return list(self._scores_by_call[index])
        return [0.0 for _ in passages]


class FakeEvalStore:
    def __init__(
        self,
        batches: Sequence[Sequence[Candidate]] = (),
        version: int = 2,
    ) -> None:
        self._batches = [list(batch) for batch in batches]
        self._version = version
        self.search_calls: list[tuple[str, SearchFilters, int, int]] = []

    def index_version(self) -> int:
        return self._version

    def visibility(self, as_of: datetime) -> Visibility:
        return Visibility(document_count=1, latest_written_at=utc_time(2026, 3, 1))

    def hybrid_search(
        self,
        embedding: Sequence[float],
        text: str,
        filters: SearchFilters,
        limit: int,
        rrf_k: int,
    ) -> list[Candidate]:
        index = len(self.search_calls)
        self.search_calls.append((text, filters, limit, rrf_k))
        if index < len(self._batches):
            return list(self._batches[index])
        return []


def make_gemini_client(handler) -> GeminiClient:
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return GeminiClient(
        client=http_client,
        base_url="http://127.0.0.1:8080",
        api_key="test-key",
        model="gemini-3.5-flash",
        requests_per_minute=6000,
        max_retries=0,
        clock=SteppingClock(step=0.0),
        sleeper=lambda seconds: None,
    )


def gemini_ok(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"candidates": [{"content": {"parts": [{"text": text}]}}]},
    )


def test_load_dataset_valid_round_trip_and_evidence_matching(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    write_jsonl(corpus_path, sample_corpus_rows())
    write_jsonl(questions_path, sample_question_rows())

    dataset = load_dataset(corpus_path, questions_path)

    assert len(dataset.documents) == 3
    assert len(dataset.parsed) == 3
    assert len(dataset.questions) == 2
    assert dataset.questions[0].answerable is True
    assert dataset.questions[0].doc_types == ("thesis",)
    assert dataset.questions[0].asset == "BTC"
    assert dataset.questions[1].answerable is False

    assert normalize_text("  BTC\n\tHalving  ") == "btc halving"
    evidence = dataset.questions[0].evidence[0]
    assert evidence_matches(
        evidence, "thesis/btc.md", "HALVING   CUTS\nnewly issued block supply."
    )
    assert not evidence_matches(
        evidence, "journal/eth-staking.md", "halving cuts newly issued block supply"
    )


@pytest.mark.parametrize(
    ("corpus_override", "questions_override", "expected_fragment"),
    [
        (
            [{**sample_corpus_rows()[0], "extra": 1}],
            sample_question_rows(),
            "unknown keys",
        ),
        (
            sample_corpus_rows(),
            [{**sample_question_rows()[0], "extra": True}],
            "unknown keys",
        ),
        (
            sample_corpus_rows(),
            [
                {
                    **sample_question_rows()[0],
                    "evidence": [
                        {
                            "source_path": "thesis/btc.md",
                            "quote": "halving cuts newly issued block supply",
                            "extra": 1,
                        }
                    ],
                }
            ],
            "unknown keys",
        ),
        (
            [{**sample_corpus_rows()[0], "doc_type": "podcast"}],
            sample_question_rows(),
            "doc_type",
        ),
        (
            sample_corpus_rows(),
            [{**sample_question_rows()[0], "category": "guessing"}],
            "category",
        ),
        (
            sample_corpus_rows(),
            [{**sample_question_rows()[0], "doc_types": ["unknown"]}],
            "doc_types",
        ),
        (
            [{**sample_corpus_rows()[0], "source_path": "../thesis/btc.md"}],
            sample_question_rows(),
            "relative POSIX path",
        ),
        (
            [{**sample_corpus_rows()[0], "source_path": "/thesis/btc.md"}],
            sample_question_rows(),
            "relative POSIX path",
        ),
        (
            [{**sample_corpus_rows()[0], "source_path": "thesis\\btc.md"}],
            sample_question_rows(),
            "relative POSIX path",
        ),
        (
            [{**sample_corpus_rows()[0], "source_path": "thesis/btc.txt"}],
            sample_question_rows(),
            "relative POSIX path",
        ),
        (
            [{**sample_corpus_rows()[0], "source_path": "thesis/.hidden.md"}],
            sample_question_rows(),
            "relative POSIX path",
        ),
        (
            [{**sample_corpus_rows()[0], "source_path": "C:btc.md"}],
            sample_question_rows(),
            "relative POSIX path",
        ),
        (
            [{**sample_corpus_rows()[0], "source_path": "thesis/a:b.md"}],
            sample_question_rows(),
            "relative POSIX path",
        ),
        (
            [{**sample_corpus_rows()[0], "source_path": "thesis/a\nb.md"}],
            sample_question_rows(),
            "relative POSIX path",
        ),
        (
            [{**sample_corpus_rows()[0], "title": "Line one\nLine two"}],
            sample_question_rows(),
            "one line",
        ),
        (
            [{**sample_corpus_rows()[0], "title": "Line one\rLine two"}],
            sample_question_rows(),
            "one line",
        ),
        (
            [
                json.dumps(
                    {**sample_corpus_rows()[0], "title": "Line one\u2028Line two"}
                )
            ],
            sample_question_rows(),
            "one line",
        ),
        (
            [{**sample_corpus_rows()[0], "asset": "BTC\nETH"}],
            sample_question_rows(),
            "one line",
        ),
        (
            [{**sample_corpus_rows()[0], "written_at": "2026-03-01\nasset: ETH"}],
            sample_question_rows(),
            "one line",
        ),
        (
            [{**sample_corpus_rows()[0], "body": "Bad\x00body text here."}],
            sample_question_rows(),
            "NUL",
        ),
        (
            [{**sample_corpus_rows()[0], "sources": ["public\x00note"]}],
            sample_question_rows(),
            "NUL",
        ),
        (
            [{**sample_corpus_rows()[0], "sources": ["\x00"]}],
            sample_question_rows(),
            "NUL",
        ),
        (
            sample_corpus_rows(),
            [{**sample_question_rows()[0], "doc_types": ["thesis\x00"]}],
            "NUL",
        ),
        (
            sample_corpus_rows(),
            [
                {
                    **sample_question_rows()[0],
                    "evidence": [
                        {
                            "source_path": "thesis/btc.md",
                            "quote": "this quote does not exist anywhere",
                        }
                    ],
                }
            ],
            "quote is not in",
        ),
        (
            sample_corpus_rows(),
            [
                {
                    **sample_question_rows()[0],
                    "evidence": [
                        {
                            "source_path": "thesis/btc.md",
                            "quote": "x" * (MIN_QUOTE_CHARACTERS - 1),
                        }
                    ],
                }
            ],
            "quote must hold",
        ),
        (
            sample_corpus_rows(),
            [
                {
                    **sample_question_rows()[0],
                    "evidence": [
                        {
                            "source_path": "thesis/btc.md",
                            "quote": "x" * (MAX_QUOTE_CHARACTERS + 1),
                        }
                    ],
                }
            ],
            "quote must hold",
        ),
        (
            sample_corpus_rows(),
            [
                {
                    **sample_question_rows()[0],
                    "doc_types": ["research"],
                    "evidence": [
                        {
                            "source_path": "research/future-note.md",
                            "quote": "published after the evaluation cutoff",
                        }
                    ],
                }
            ],
            "written after as_of",
        ),
        (
            sample_corpus_rows(),
            [
                {
                    **sample_question_rows()[0],
                    "doc_types": ["journal"],
                    "asset": None,
                }
            ],
            "outside the doc_types filter",
        ),
        (
            sample_corpus_rows(),
            [
                {
                    **sample_question_rows()[0],
                    "doc_types": [],
                    "asset": "ETH",
                }
            ],
            "outside the asset filter",
        ),
        (
            sample_corpus_rows(),
            [
                {
                    **sample_question_rows()[1],
                    "evidence": [
                        {
                            "source_path": "thesis/btc.md",
                            "quote": "halving cuts newly issued block supply",
                        }
                    ],
                }
            ],
            "unanswerable question holds evidence",
        ),
        (
            sample_corpus_rows(),
            [{**sample_question_rows()[0], "evidence": []}],
            "answerable question needs evidence",
        ),
        (
            sample_corpus_rows(),
            [sample_question_rows()[0], sample_question_rows()[0]],
            "is repeated",
        ),
        (
            [sample_corpus_rows()[0], sample_corpus_rows()[0]],
            sample_question_rows(),
            "repeats",
        ),
        (
            [],
            sample_question_rows(),
            "corpus holds no documents",
        ),
        (
            sample_corpus_rows(),
            [],
            "questions file holds no questions",
        ),
        (
            sample_corpus_rows(),
            [{**sample_question_rows()[0], "as_of": "2026-06-01T00:00:00"}],
            "offset",
        ),
        (
            sample_corpus_rows(),
            [
                {
                    **sample_question_rows()[0],
                    "question": "q" * (MAX_QUESTION_CHARACTERS + 1),
                }
            ],
            "at most",
        ),
    ],
)
def test_load_dataset_rejects_invalid_inputs(
    tmp_path: Path,
    corpus_override: Sequence[object],
    questions_override: Sequence[object],
    expected_fragment: str,
) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    write_jsonl(corpus_path, corpus_override)
    write_jsonl(questions_path, questions_override)

    with pytest.raises(DatasetError, match=expected_fragment):
        load_dataset(corpus_path, questions_path)


def test_load_dataset_rejects_malformed_jsonl(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    write_jsonl(questions_path, sample_question_rows())

    corpus_path.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="not JSON"):
        load_dataset(corpus_path, questions_path)

    corpus_path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="not a JSON object"):
        load_dataset(corpus_path, questions_path)


def test_write_corpus_creates_subfolders_and_rejects_non_empty_directory(
    tmp_path: Path,
) -> None:
    document = CorpusDocument(
        source_path="thesis/nested/btc.md",
        title="Bitcoin Thesis",
        doc_type="thesis",
        asset="BTC",
        written_at="2026-03-01",
        body="Halving lowers issuance.",
        sources=(),
    )
    target_dir = tmp_path / "knowledge"
    target_dir.mkdir()
    write_corpus([document], target_dir)

    written_file = target_dir / "thesis" / "nested" / "btc.md"
    assert written_file.exists()
    content = written_file.read_text(encoding="utf-8")
    assert "title: Bitcoin Thesis\n" in content
    assert "asset: BTC\n" in content
    assert content.endswith("Halving lowers issuance.\n")

    with pytest.raises(DatasetError, match="must be empty"):
        write_corpus([document], target_dir)


@pytest.mark.parametrize(
    ("field", "bad_value", "expected_fragment"),
    [
        ("source_path", "../escape.md", "relative POSIX path"),
        ("source_path", "C:escape.md", "relative POSIX path"),
        ("source_path", "thesis/nested\nline.md", "relative POSIX path"),
        ("title", "Title\nasset: ETH", "one line"),
        ("doc_type", "thesis\r\n", "one line"),
        ("asset", "BTC\u2028ETH", "one line"),
        ("written_at", "2026-03-01\n---", "one line"),
    ],
)
def test_write_corpus_rejects_invalid_path_and_front_matter_before_writing(
    tmp_path: Path, field: str, bad_value: str, expected_fragment: str
) -> None:
    fields: dict[str, object] = {
        "source_path": "thesis/btc.md",
        "title": "Bitcoin Thesis",
        "doc_type": "thesis",
        "asset": "BTC",
        "written_at": "2026-03-01",
        "body": "Halving lowers issuance.",
        "sources": (),
    }
    fields[field] = bad_value
    document = CorpusDocument(
        source_path=str(fields["source_path"]),
        title=str(fields["title"]),
        doc_type=str(fields["doc_type"]),
        asset=None if fields["asset"] is None else str(fields["asset"]),
        written_at=str(fields["written_at"]),
        body=str(fields["body"]),
        sources=(),
    )
    target_dir = tmp_path / "knowledge"
    target_dir.mkdir()

    with pytest.raises(DatasetError, match=expected_fragment):
        write_corpus([document], target_dir)

    assert list(target_dir.iterdir()) == []


def test_metrics_recall_mrr_status_percentile_and_variant_aggregation() -> None:
    multi_question = make_question(
        question_id="m1",
        category=Category.MULTI_DOCUMENT,
        evidence=(
            Evidence("thesis/btc.md", "first evidence quote here"),
            Evidence("journal/eth-staking.md", "second evidence quote here"),
        ),
    )
    single_question = make_question(question_id="s1", category=Category.SINGLE_FACT)
    unanswerable_question = make_question(
        question_id="u1", category=Category.UNANSWERABLE, evidence=()
    )

    record_multi = ScoredRecord(
        question=multi_question,
        status="ok",
        evidence_ranks=((), (0,), (0,), (), (1,), ()),
        candidate_scores=(0.8, 0.4),
        lookahead_count=0,
        total_ms=100,
        attempts=2,
    )
    record_single = ScoredRecord(
        question=single_question,
        status="insufficient",
        evidence_ranks=((0,),),
        candidate_scores=(0.2,),
        lookahead_count=1,
        total_ms=300,
        attempts=3,
    )
    record_unanswerable = ScoredRecord(
        question=unanswerable_question,
        status="insufficient",
        evidence_ranks=((),),
        candidate_scores=(0.1,),
        lookahead_count=0,
        total_ms=200,
        attempts=1,
    )
    record_no_rerank = ScoredRecord(
        question=single_question,
        status=None,
        evidence_ranks=((), (0,)),
        candidate_scores=(),
        lookahead_count=0,
        total_ms=50,
        attempts=1,
    )

    assert recall_at(record_multi, 1) == pytest.approx(0.0)
    assert recall_at(record_multi, 3) == pytest.approx(0.5)
    assert recall_at(record_multi, 5) == pytest.approx(1.0)
    assert recall_at(record_unanswerable, 5) == pytest.approx(0.0)

    assert reciprocal_rank(record_multi, 10) == pytest.approx(0.5)
    assert reciprocal_rank(record_multi, 1) == pytest.approx(0.0)
    assert reciprocal_rank(record_single, 1) == pytest.approx(1.0)
    assert reciprocal_rank(record_unanswerable, 10) == pytest.approx(0.0)

    assert status_correct(record_multi) is True
    assert status_correct(record_single) is False
    assert status_correct(record_unanswerable) is True
    assert status_correct(record_no_rerank) is None

    assert percentile([], 0.5) == 0
    assert percentile([42], 0.95) == 42
    assert percentile([500, 100, 400, 200, 300], 0.5) == 300
    assert percentile(list(range(1, 21)), 0.95) == 19

    summary = variant_metrics("A", [record_multi, record_single, record_unanswerable])
    assert summary.answerable == 2
    assert summary.recall_at_5 == pytest.approx(1.0)
    assert summary.reciprocal_rank == pytest.approx(0.75)
    assert summary.hit_at_1 == pytest.approx(0.5)
    assert summary.status_accuracy == pytest.approx(2 / 3)
    assert summary.lookahead_violations == 1
    assert summary.latency_p50_ms == 200
    assert summary.latency_p95_ms == 300
    assert summary.mean_attempts == pytest.approx(2.0)
    assert summary.recall_by_category == {"single_fact": 1.0, "multi_document": 1.0}

    no_rerank_summary = variant_metrics("C", [record_no_rerank])
    assert no_rerank_summary.status_accuracy is None


def test_threshold_point_and_five_fold_calibration_with_tie_breaking() -> None:
    positive = ScoredRecord(
        question=make_question(question_id="p1"),
        status="ok",
        evidence_ranks=((0,),),
        candidate_scores=(0.8,),
        lookahead_count=0,
        total_ms=10,
        attempts=1,
    )
    negative = ScoredRecord(
        question=make_question(
            question_id="n1", category=Category.UNANSWERABLE, evidence=()
        ),
        status="insufficient",
        evidence_ranks=((),),
        candidate_scores=(0.1,),
        lookahead_count=0,
        total_ms=10,
        attempts=1,
    )

    empty_point = threshold_point([], 0.3)
    assert empty_point.balanced_accuracy == pytest.approx(0.0)
    assert math.isnan(empty_point.true_positive_rate)
    assert math.isnan(empty_point.true_negative_rate)

    positives_only = threshold_point([positive], 0.3)
    assert positives_only.balanced_accuracy == pytest.approx(1.0)
    assert positives_only.true_positive_rate == pytest.approx(1.0)
    assert math.isnan(positives_only.true_negative_rate)

    negatives_only = threshold_point([negative], 0.3)
    assert negatives_only.balanced_accuracy == pytest.approx(1.0)
    assert math.isnan(negatives_only.true_positive_rate)
    assert negatives_only.true_negative_rate == pytest.approx(1.0)

    balanced_records = [
        ScoredRecord(
            question=make_question(question_id=f"p{index}"),
            status="ok",
            evidence_ranks=((0,),),
            candidate_scores=(0.8,),
            lookahead_count=0,
            total_ms=10,
            attempts=1,
        )
        for index in range(1, 6)
    ] + [
        ScoredRecord(
            question=make_question(
                question_id=f"u{index}", category=Category.UNANSWERABLE, evidence=()
            ),
            status="insufficient",
            evidence_ranks=((),),
            candidate_scores=(0.1,),
            lookahead_count=0,
            total_ms=10,
            attempts=1,
        )
        for index in range(1, 6)
    ]

    calibration = calibrate(balanced_records, current_threshold=0.35)
    assert len(calibration.curve) == len(THRESHOLD_GRID)
    assert len(calibration.folds) == 5
    assert all(fold.held_out_questions == 2 for fold in calibration.folds)
    assert all(
        fold.chosen_threshold == pytest.approx(0.35) for fold in calibration.folds
    )
    assert calibration.mean_held_out_score == pytest.approx(1.0)
    assert calibration.current_score == pytest.approx(1.0)


def test_parse_verdict_valid_embedded_null_and_invalid_cases() -> None:
    embedded = (
        "Here is the grading:\n```json\n"
        '{"correct": true, "grounded": null, "reason": "  Matches\\nreference  "}\n```'
    )
    verdict = parse_verdict(embedded)
    assert verdict.correct is True
    assert verdict.grounded is None
    assert verdict.reason == "Matches reference"

    long_reason = "x" * 500
    truncated = parse_verdict(
        json.dumps({"correct": False, "grounded": False, "reason": long_reason})
    )
    assert len(truncated.reason) == 400

    for bad_text in [
        "no braces here",
        "{not valid json}",
        '{"correct": "yes", "grounded": true, "reason": "bad type"}',
        '{"correct": 1, "grounded": true, "reason": "int not bool"}',
        '{"correct": true, "grounded": "no", "reason": "bad grounded"}',
        '{"correct": true, "grounded": true, "reason": 123}',
    ]:
        with pytest.raises(ValueError):
            parse_verdict(bad_text)


def test_answer_judge_rag_closest_note_long_context_filters_and_error_handling() -> (
    None
):
    question = make_question(
        as_of=utc_time(2026, 6, 1),
        doc_types=("thesis",),
        asset="BTC",
    )
    passage = Passage(
        title="Bitcoin Halving Thesis",
        written_at="2026-03-01",
        doc_type="thesis",
        section="Supply",
        content="Halving cuts new supply.",
    )

    captured_answer_bodies: list[dict[str, object]] = []
    captured_judge_bodies: list[dict[str, object]] = []

    def answer_handler(request: httpx.Request) -> httpx.Response:
        captured_answer_bodies.append(json.loads(request.content.decode("utf-8")))
        return gemini_ok(
            "Per Bitcoin Halving Thesis (2026-03-01), halving cuts supply."
        )

    def judge_handler(request: httpx.Request) -> httpx.Response:
        captured_judge_bodies.append(json.loads(request.content.decode("utf-8")))
        return gemini_ok('{"correct": true, "grounded": true, "reason": "Supported."}')

    judge = AnswerJudge(
        answerer=make_gemini_client(answer_handler),
        judge=make_gemini_client(judge_handler),
        clock=SteppingClock(step=0.02),
    )

    insufficient_with_closest = judge.rag(question, "insufficient", [passage])
    assert insufficient_with_closest.mode is AnswerMode.RAG
    assert insufficient_with_closest.correct is True
    assert insufficient_with_closest.grounded is True
    assert insufficient_with_closest.error is None
    sent_notes = json.dumps(captured_answer_bodies[-1])
    assert CLOSEST_NOTE in sent_notes
    assert "Bitcoin Halving Thesis" in sent_notes

    insufficient_empty = judge.rag(question, "insufficient", [])
    assert insufficient_empty.error is None
    assert NO_NOTES in json.dumps(captured_answer_bodies[-1])

    corpus_rows = sample_corpus_rows()
    documents = tuple(
        CorpusDocument(
            source_path=str(row["source_path"]),
            title=str(row["title"]),
            doc_type=str(row["doc_type"]),
            asset=None if row["asset"] is None else str(row["asset"]),
            written_at=str(row["written_at"]),
            body=str(row["body"]),
            sources=(),
        )
        for row in corpus_rows
    )
    from ml_worker.rag.documents import parse_document

    parsed = {
        doc.source_path: parse_document(doc.source_path, doc.markdown().encode("utf-8"))
        for doc in documents
    }
    long_record = judge.long_context(question, documents, parsed)
    assert long_record.mode is AnswerMode.LONG_CONTEXT
    long_prompt = json.dumps(captured_answer_bodies[-1])
    assert "Bitcoin Halving Thesis" in long_prompt
    assert "Ethereum Staking Notes" not in long_prompt
    assert "Late Macro Note" not in long_prompt
    assert "(no notes given to the judge)" in json.dumps(captured_judge_bodies[-1])

    non_fatal_answer_judge = AnswerJudge(
        answerer=make_gemini_client(lambda req: httpx.Response(503, text="down")),
        judge=make_gemini_client(judge_handler),
        clock=SteppingClock(),
    )
    failed_answer = non_fatal_answer_judge.rag(question, "ok", [passage])
    assert failed_answer.answer is None
    assert failed_answer.error == "answer: server"

    bad_verdict_judge = AnswerJudge(
        answerer=make_gemini_client(answer_handler),
        judge=make_gemini_client(lambda req: gemini_ok("not json at all")),
        clock=SteppingClock(),
    )
    failed_grade = bad_verdict_judge.rag(question, "ok", [passage])
    assert failed_grade.answer is not None
    assert failed_grade.correct is None
    assert failed_grade.error is not None
    assert failed_grade.error.startswith("judge:")

    fatal_judge = AnswerJudge(
        answerer=make_gemini_client(
            lambda req: httpx.Response(429, text="GenerateRequestsPerDayPerProject")
        ),
        judge=make_gemini_client(judge_handler),
        clock=SteppingClock(),
    )
    with pytest.raises(GeminiError) as fatal_error:
        fatal_judge.rag(question, "ok", [passage])
    assert fatal_error.value.kind is GeminiErrorKind.QUOTA_EXHAUSTED
    assert fatal_error.value.fatal is True


def test_retrieval_runner_single_no_rerank_lookahead_and_agent_modes() -> None:
    as_of = utc_time(2026, 6, 1)
    question = make_question(
        question_id="q1",
        as_of=as_of,
        evidence=(Evidence("thesis/btc.md", "halving cuts new supply"),),
    )

    candidates = [
        make_candidate(
            chunk_uuid=uuid.UUID(int=index + 1),
            title=f"Doc {index}",
            source_path="thesis/btc.md" if index == 2 else f"research/d{index}.md",
            written_at=as_of + timedelta(days=1)
            if index == 1
            else utc_time(2026, 3, 1),
            content=(
                "Bitcoin halving cuts new supply." if index == 2 else f"Filler {index}"
            ),
            fusion_score=0.01 * (index + 1),
        )
        for index in range(12)
    ]
    rerank_scores = [0.10] * 12
    rerank_scores[1] = 0.70
    rerank_scores[2] = 0.90

    embedder = FakeEmbedder()
    reranker = FakeReranker(scores_by_call=(rerank_scores,))
    runner = RetrievalRunner(
        settings=QuerySettings(score_threshold=0.3),
        embedder=embedder,
        reranker=reranker,
        rewriter=RelaxingRewriter(),
        clock=SteppingClock(step=0.005),
    )
    store_b = FakeEvalStore(batches=(candidates,))
    record_b = runner.run(VARIANTS_BY_KEY["B"], question, store_b)

    assert record_b.variant == "B"
    assert record_b.status == "ok"
    assert record_b.attempts == 1
    assert record_b.rewrite_mode == RewriteMode.NONE.value
    assert len(record_b.ranked) == RANKED_LIMIT
    assert len(record_b.candidate_scores) == 12
    assert record_b.ranked[0].score == pytest.approx(0.90)
    assert record_b.ranked[0].evidence == (0,)
    assert record_b.ranked[0].lookahead is False
    assert record_b.ranked[1].score == pytest.approx(0.70)
    assert record_b.ranked[1].lookahead is True

    reranker_c = FakeReranker()
    runner_c = RetrievalRunner(
        settings=QuerySettings(score_threshold=0.3),
        embedder=FakeEmbedder(),
        reranker=reranker_c,
        rewriter=RelaxingRewriter(),
        clock=SteppingClock(),
    )
    record_c = runner_c.run(
        VARIANTS_BY_KEY["C"], question, FakeEvalStore(batches=(candidates,))
    )
    assert reranker_c.calls == []
    assert record_c.status is None
    assert record_c.candidate_scores == ()
    assert record_c.ranked[0].score == pytest.approx(0.12)

    weak_candidate = make_candidate(title="Weak Match", written_at=utc_time(2026, 3, 1))
    runner_a = RetrievalRunner(
        settings=QuerySettings(score_threshold=0.5),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(scores_by_call=([0.22], [0.22])),
        rewriter=RelaxingRewriter(),
        clock=SteppingClock(step=0.01),
    )
    record_a = runner_a.run(
        VARIANTS_BY_KEY["A"],
        question,
        FakeEvalStore(batches=([weak_candidate], [weak_candidate])),
    )
    assert record_a.variant == "A"
    assert record_a.status == "insufficient"
    assert len(record_a.ranked) == 1
    assert record_a.ranked[0].score == pytest.approx(0.22)
    assert record_a.candidate_scores == ()
    assert "total_ms" in record_a.timings

    chunks = [IndexedChunk(source_path="thesis/btc.md", content="unrelated text only")]
    assert missing_labels([question], chunks) == ["q1 evidence[0]"]
    assert (
        missing_labels(
            [question],
            [
                IndexedChunk(
                    source_path="thesis/btc.md",
                    content="Bitcoin HALVING cuts new supply.",
                )
            ],
        )
        == []
    )


def test_eval_settings_validation_and_secret_redaction() -> None:
    defaults = EvalSettings.from_environment({})
    assert defaults.judge_model == DEFAULT_JUDGE_MODEL
    assert defaults.answer_requests_per_minute == DEFAULT_ANSWER_REQUESTS_PER_MINUTE
    with pytest.raises(ConfigurationError, match="RAG_EVAL_PREFIX_URL"):
        defaults.database_url(IndexKind.PREFIX)
    with pytest.raises(ConfigurationError, match="RAG_EVAL_PLAIN_URL"):
        defaults.database_url(IndexKind.PLAIN)

    configured = EvalSettings.from_environment(
        {
            "RAG_EVAL_PREFIX_URL": "postgresql://eval:secret_prefix@127.0.0.1:5433/prefix",
            "RAG_EVAL_PLAIN_URL": "postgresql://eval:secret_plain@127.0.0.1:5433/plain",
            "RAG_EVAL_ANSWER_MODEL": "gemini-2.5-flash-lite",
            "RAG_EVAL_JUDGE_MODEL": "gemini-2.5-pro",
            "RAG_EVAL_REQUESTS_PER_MINUTE": "10",
        }
    )
    assert configured.database_url(IndexKind.PREFIX).endswith("/prefix")
    assert configured.database_url(IndexKind.PLAIN).endswith("/plain")
    rendered = repr(configured)
    assert "secret_prefix" not in rendered
    assert "secret_plain" not in rendered

    for bad_env in (
        {"RAG_EVAL_ANSWER_MODEL": "invalid model!"},
        {"RAG_EVAL_JUDGE_MODEL": "bad/model"},
        {"RAG_EVAL_REQUESTS_PER_MINUTE": "0"},
        {"RAG_EVAL_REQUESTS_PER_MINUTE": "abc"},
    ):
        with pytest.raises(ConfigurationError):
            EvalSettings.from_environment(bad_env)


def test_report_evaluate_eliminates_nan_and_rejects_invalid_records() -> None:
    question = make_question(question_id="q1")
    retrieval_rows: list[dict[str, object]] = [
        {
            "question_id": "q1",
            "variant": "B",
            "status": "ok",
            "attempts": 1,
            "rewrite_mode": "none",
            "ranked": [{"evidence": [0], "lookahead": False}],
            "candidate_scores": [0.85],
            "timings": {"total_ms": 25},
        },
        {
            "question_id": "q1",
            "variant": "C",
            "status": None,
            "attempts": 1,
            "rewrite_mode": "none",
            "ranked": [{"evidence": [0], "lookahead": False}],
            "candidate_scores": [],
            "timings": {"total_ms": 12},
        },
    ]
    answer_rows: list[dict[str, object]] = [
        {
            "question_id": "q1",
            "mode": "rag",
            "answer": "Halving cuts supply.",
            "input_characters": 400,
            "answer_ms": 120,
            "correct": True,
            "grounded": True,
            "judge_reason": "Supported.",
            "error": None,
        },
        {
            "question_id": "q1",
            "mode": "long_context",
            "answer": "Halving cuts supply.",
            "input_characters": 4000,
            "answer_ms": 300,
            "correct": True,
            "grounded": None,
            "judge_reason": "Correct.",
            "error": None,
        },
        {
            "question_id": "q1",
            "mode": "rag",
            "answer": None,
            "input_characters": 400,
            "answer_ms": 0,
            "correct": None,
            "grounded": None,
            "judge_reason": None,
            "error": "answer: timeout",
        },
    ]

    manifest: dict[str, object] = {"run_id": "test-run", "questions": 1}
    summary, markdown = evaluate(manifest, retrieval_rows, answer_rows, [question], 0.3)

    serialized = json.dumps(summary, allow_nan=False)
    assert "NaN" not in serialized
    assert re.search(r"\bnan\b", markdown, re.IGNORECASE) is None
    assert "| C no reranker |" in markdown
    assert "| n/a |" in markdown
    assert "## Threshold calibration (variant B)" in markdown
    assert "## Answers: RAG vs long context" in markdown

    summarized_answers = answer_summary(answer_rows)
    assert summarized_answers["rag"]["answers"] == 2
    assert summarized_answers["rag"]["errors"] == 1
    assert summarized_answers["rag"]["correct_rate"] == pytest.approx(1.0)
    assert summarized_answers["long_context"]["grounded_rate"] is None

    with pytest.raises(ReportError, match="unknown question"):
        scored_records(
            [
                {
                    "question_id": "missing",
                    "ranked": [],
                    "timings": {},
                    "candidate_scores": [],
                }
            ],
            {"q1": question},
        )
    with pytest.raises(ReportError, match="unexpected shape"):
        scored_records(
            [
                {
                    "question_id": "q1",
                    "ranked": "bad",
                    "timings": {},
                    "candidate_scores": [],
                }
            ],
            {"q1": question},
        )


def test_cli_check_report_and_answer_resume_retry_and_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    write_jsonl(corpus_path, sample_corpus_rows())
    write_jsonl(questions_path, sample_question_rows())

    exit_code = eval_main.main(
        ["check", "--corpus", str(corpus_path), "--questions", str(questions_path)]
    )
    assert exit_code == eval_main.EXIT_OK
    check_output = capsys.readouterr().out
    assert "documents: 3" in check_output
    assert "questions: 2" in check_output

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_jsonl(
        run_dir / "retrieval.jsonl",
        [
            {
                "question_id": "q1",
                "variant": "A",
                "status": "ok",
                "attempts": 1,
                "rewrite_mode": "none",
                "ranked": [
                    {
                        "title": "Bitcoin Halving Thesis",
                        "written_at": "2026-03-01T00:00:00+00:00",
                        "doc_type": "thesis",
                        "section": "Supply",
                        "content": "Bitcoin halving cuts newly issued block supply in half.",
                        "evidence": [0],
                        "lookahead": False,
                    }
                ],
                "candidate_scores": [],
                "timings": {"total_ms": 20},
            },
            {
                "question_id": "q2",
                "variant": "A",
                "status": "insufficient",
                "attempts": 2,
                "rewrite_mode": "relaxed",
                "ranked": [],
                "candidate_scores": [],
                "timings": {"total_ms": 30},
            },
        ],
    )
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"run_id": "run", "score_threshold": 0.3}) + "\n", encoding="utf-8"
    )

    monkeypatch.setenv("RAG_DATABASE_CLASS", "demo")
    monkeypatch.setenv("RAG_LLM_BILLING_TIER", "free")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("RAG_LLM_MAX_RETRIES", "0")
    monkeypatch.setenv("RAG_EVAL_REQUESTS_PER_MINUTE", "6000")
    monkeypatch.setenv("RAG_EVAL_ANSWER_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("RAG_EVAL_JUDGE_MODEL", "gemini-2.5-flash")

    phase_one_calls = {"count": 0}

    def phase_one_handler(request: httpx.Request) -> httpx.Response:
        phase_one_calls["count"] += 1
        step = phase_one_calls["count"]
        if step == 1:
            return gemini_ok("Halving cuts block supply.")
        if step == 2:
            return gemini_ok('{"correct": true, "grounded": true, "reason": "OK"}')
        if step == 3:
            return httpx.Response(503, text="temporary outage")
        return httpx.Response(429, text="GenerateRequestsPerDayPerProject")

    monkeypatch.setattr(
        eval_main,
        "create_http_client",
        lambda user_agent: httpx.Client(
            transport=httpx.MockTransport(phase_one_handler)
        ),
    )
    first_exit = eval_main.main(
        [
            "answer",
            "--corpus",
            str(corpus_path),
            "--questions",
            str(questions_path),
            "--run",
            str(run_dir),
        ]
    )
    assert first_exit == eval_main.EXIT_ABORTED
    partial_rows = read_jsonl(run_dir / "answers.jsonl")
    assert len(partial_rows) == 2
    assert partial_rows[0]["question_id"] == "q1"
    assert partial_rows[0]["mode"] == "rag"
    assert partial_rows[0]["error"] is None
    assert partial_rows[1]["question_id"] == "q1"
    assert partial_rows[1]["mode"] == "long_context"
    assert partial_rows[1]["error"] == "answer: server"

    manifest_before_mismatch = manifest_path.read_text(encoding="utf-8")
    answers_before_mismatch = (run_dir / "answers.jsonl").read_text(encoding="utf-8")
    monkeypatch.setenv("RAG_EVAL_ANSWER_MODEL", "gemini-2.5-pro")
    mismatch_exit = eval_main.main(
        [
            "answer",
            "--corpus",
            str(corpus_path),
            "--questions",
            str(questions_path),
            "--run",
            str(run_dir),
        ]
    )
    assert mismatch_exit == eval_main.EXIT_ABORTED
    assert manifest_path.read_text(encoding="utf-8") == manifest_before_mismatch
    assert (run_dir / "answers.jsonl").read_text(
        encoding="utf-8"
    ) == answers_before_mismatch

    monkeypatch.setenv("RAG_EVAL_ANSWER_MODEL", "gemini-2.5-flash-lite")
    phase_two_calls = {"count": 0}

    def phase_two_handler(request: httpx.Request) -> httpx.Response:
        phase_two_calls["count"] += 1
        if phase_two_calls["count"] % 2 == 1:
            return gemini_ok("Resumed answer.")
        return gemini_ok('{"correct": true, "grounded": null, "reason": "Resumed OK"}')

    monkeypatch.setattr(
        eval_main,
        "create_http_client",
        lambda user_agent: httpx.Client(
            transport=httpx.MockTransport(phase_two_handler)
        ),
    )
    resumed_exit = eval_main.main(
        [
            "answer",
            "--corpus",
            str(corpus_path),
            "--questions",
            str(questions_path),
            "--run",
            str(run_dir),
        ]
    )
    assert resumed_exit == eval_main.EXIT_OK
    assert phase_two_calls["count"] == 6
    final_rows = read_jsonl(run_dir / "answers.jsonl")
    assert len(final_rows) == 4
    assert all(row["error"] is None for row in final_rows)
    assert {(row["question_id"], row["mode"]) for row in final_rows} == {
        ("q1", "rag"),
        ("q1", "long_context"),
        ("q2", "rag"),
        ("q2", "long_context"),
    }
    assert final_rows[0]["answer"] == "Halving cuts block supply."

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_data["answers"] == {
        "answer_model": "gemini-2.5-flash-lite",
        "judge_model": "gemini-2.5-flash",
        "answer_prompt": ANSWER_PROMPT_VERSION,
        "judge_prompt": JUDGE_PROMPT_VERSION,
    }

    report_exit = eval_main.main(
        [
            "report",
            "--corpus",
            str(corpus_path),
            "--questions",
            str(questions_path),
            "--run",
            str(run_dir),
        ]
    )
    assert report_exit == eval_main.EXIT_OK
    summary_json = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["answers"]["rag"]["answers"] == 2
    assert summary_json["answers"]["rag"]["errors"] == 0
    assert (run_dir / "report.md").exists()


def test_read_jsonl_and_read_json_object_handle_missing_encoding_and_corrupt_json(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(ReportError, match="missing"):
        read_jsonl(missing)
    with pytest.raises(ReportError, match="missing"):
        read_json_object(missing)

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ReportError, match="not UTF-8"):
        read_jsonl(bad_utf8)
    with pytest.raises(ReportError, match="not UTF-8"):
        read_json_object(bad_utf8)

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{broken\n", encoding="utf-8")
    with pytest.raises(ReportError, match="not valid JSON"):
        read_jsonl(corrupt)
    with pytest.raises(ReportError, match="not valid JSON"):
        read_json_object(corrupt)

    non_object = tmp_path / "array.json"
    non_object.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ReportError, match="not a JSON object"):
        read_jsonl(non_object)
    with pytest.raises(ReportError, match="not a JSON object"):
        read_json_object(non_object)

    valid_jsonl = tmp_path / "valid.jsonl"
    valid_jsonl.write_text('\n{"a": 1}\n\n{"b": 2}\n', encoding="utf-8")
    assert read_jsonl(valid_jsonl) == [{"a": 1}, {"b": 2}]

    valid_object = tmp_path / "valid.json"
    valid_object.write_text('{"run_id": "ok"}\n', encoding="utf-8")
    assert read_json_object(valid_object) == {"run_id": "ok"}


def test_cli_report_and_answer_abort_cleanly_on_corrupt_run_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    write_jsonl(corpus_path, sample_corpus_rows())
    write_jsonl(questions_path, sample_question_rows())

    answer_settings = {
        "answer_model": "gemini-2.5-flash-lite",
        "judge_model": "gemini-2.5-flash",
        "answer_prompt": ANSWER_PROMPT_VERSION,
        "judge_prompt": JUDGE_PROMPT_VERSION,
    }
    monkeypatch.setenv("RAG_DATABASE_CLASS", "demo")
    monkeypatch.setenv("RAG_LLM_BILLING_TIER", "free")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("RAG_EVAL_ANSWER_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("RAG_EVAL_JUDGE_MODEL", "gemini-2.5-flash")

    def build_run_dir(name: str, with_answers: bool = False) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        write_jsonl(
            folder / "retrieval.jsonl",
            [
                {
                    "question_id": "q1",
                    "variant": "A",
                    "status": "ok",
                    "attempts": 1,
                    "rewrite_mode": "none",
                    "ranked": [],
                    "candidate_scores": [],
                    "timings": {"total_ms": 10},
                }
            ],
        )
        manifest_payload: dict[str, object] = {
            "run_id": name,
            "score_threshold": 0.3,
        }
        if with_answers:
            manifest_payload["answers"] = answer_settings
        (folder / "manifest.json").write_text(
            json.dumps(manifest_payload) + "\n", encoding="utf-8"
        )
        return folder

    for case_name, file_name, payload in (
        ("report_corrupt_manifest", "manifest.json", b"{broken"),
        ("report_array_manifest", "manifest.json", b"[1, 2]\n"),
        ("report_non_utf8_manifest", "manifest.json", b"\xff\xfe"),
        ("report_missing_manifest", "manifest.json", None),
        ("report_corrupt_retrieval", "retrieval.jsonl", b"{broken\n"),
        ("report_array_retrieval", "retrieval.jsonl", b"[1]\n"),
        ("report_corrupt_answers", "answers.jsonl", b"{broken\n"),
    ):
        run_dir = build_run_dir(case_name)
        target_file = run_dir / file_name
        if payload is None:
            target_file.unlink()
        else:
            target_file.write_bytes(payload)
        exit_code = eval_main.main(
            [
                "report",
                "--corpus",
                str(corpus_path),
                "--questions",
                str(questions_path),
                "--run",
                str(run_dir),
            ]
        )
        assert exit_code == eval_main.EXIT_ABORTED, case_name

    for case_name, file_name, payload in (
        ("answer_corrupt_manifest", "manifest.json", b"{broken"),
        ("answer_array_manifest", "manifest.json", b"[]\n"),
        ("answer_corrupt_retrieval", "retrieval.jsonl", b"{broken\n"),
    ):
        run_dir = build_run_dir(case_name)
        (run_dir / file_name).write_bytes(payload)
        exit_code = eval_main.main(
            [
                "answer",
                "--corpus",
                str(corpus_path),
                "--questions",
                str(questions_path),
                "--run",
                str(run_dir),
            ]
        )
        assert exit_code == eval_main.EXIT_ABORTED, case_name

    corrupt_answers_dir = build_run_dir("answer_corrupt_answers", with_answers=True)
    answers_file = corrupt_answers_dir / "answers.jsonl"
    answers_file.write_text('{"question_id": "q1"}\n{truncated\n', encoding="utf-8")
    original_answers = answers_file.read_text(encoding="utf-8")
    original_manifest = (corrupt_answers_dir / "manifest.json").read_text(
        encoding="utf-8"
    )
    exit_code = eval_main.main(
        [
            "answer",
            "--corpus",
            str(corpus_path),
            "--questions",
            str(questions_path),
            "--run",
            str(corrupt_answers_dir),
        ]
    )
    assert exit_code == eval_main.EXIT_ABORTED
    assert answers_file.read_text(encoding="utf-8") == original_answers
    assert (corrupt_answers_dir / "manifest.json").read_text(
        encoding="utf-8"
    ) == original_manifest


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
def temporary_eval_database() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    admin_url = database_test_url()
    if admin_url is None:
        pytest.skip("database URL is not configured")
    database_name = f"rag_eval_test_{uuid.uuid4().hex[:16]}"
    with psycopg.connect(admin_url, autocommit=True) as admin_connection:
        admin_connection.execute(f'CREATE DATABASE "{database_name}"')
    try:
        connection_info = psycopg.conninfo.conninfo_to_dict(admin_url)
        connection_info["dbname"] = database_name
        test_url = psycopg.conninfo.make_conninfo(**connection_info)
        with psycopg.connect(test_url, autocommit=True) as connection:
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
            connection.execute("CREATE EXTENSION IF NOT EXISTS pg_search")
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


def insert_chunk(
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
) -> uuid.UUID:
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    connection.execute(
        """
        INSERT INTO rag_documents (
          doc_id, source_path, title, doc_type, asset, written_at,
          content_hash, pipeline_signature, chunk_count, index_version
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 1, 1)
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
    return chunk_id


def test_eval_search_store_all_retrievals_filters_anti_lookahead_and_tsvector_edge_queries() -> (
    None
):
    for mode in Retrieval:
        assert "written_at <= %(as_of)s" in search_sql(mode)

    with temporary_eval_database() as connection:
        cutoff = utc_time(2026, 6, 15, 12, 0)
        both_chunk = insert_chunk(
            connection,
            source_path="thesis/btc.md",
            title="Bitcoin Supply Thesis",
            doc_type="thesis",
            asset="BTC",
            written_at=cutoff,
            section="Halving",
            content="Bitcoin halving reduces newly issued supply.",
            context_prefix="BTC thesis on halving supply.",
            embedding=unit_vector(0),
        )
        semantic_only_chunk = insert_chunk(
            connection,
            source_path="research/macro.md",
            title="Macro Liquidity",
            doc_type="research",
            asset="ETH",
            written_at=utc_time(2026, 5, 1),
            section="Rates",
            content="Central bank reserves and treasury liquidity.",
            context_prefix="Macro research note.",
            embedding=unit_vector(0),
        )
        lexical_only_chunk = insert_chunk(
            connection,
            source_path="journal/halving-entry.md",
            title="Halving Journal",
            doc_type="journal",
            asset="BTC",
            written_at=utc_time(2026, 5, 10),
            section="Entry",
            content="Reviewed Bitcoin halving timing carefully.",
            context_prefix="Personal journal note.",
            embedding=unit_vector(1),
        )
        future_chunk = insert_chunk(
            connection,
            source_path="thesis/btc-future.md",
            title="Future Bitcoin Note",
            doc_type="thesis",
            asset="BTC",
            written_at=cutoff + timedelta(minutes=1),
            section="Halving",
            content="Bitcoin halving future note that must never be visible.",
            context_prefix="Future BTC note.",
            embedding=unit_vector(0),
        )

        unfiltered = SearchFilters(as_of=cutoff)
        filtered = SearchFilters(as_of=cutoff, doc_types=("research",), asset="ETH")

        for mode in Retrieval:
            store = EvalSearchStore(connection, mode)
            results = store.hybrid_search(
                unit_vector(0), "Bitcoin halving", unfiltered, limit=10, rrf_k=60
            )
            returned_ids = [item.chunk_id for item in results]
            assert future_chunk not in returned_ids, mode
            assert both_chunk in returned_ids, mode

            filtered_results = store.hybrid_search(
                unit_vector(0), "treasury liquidity", filtered, limit=10, rrf_k=60
            )
            assert [item.chunk_id for item in filtered_results] == [
                semantic_only_chunk
            ], mode

        semantic_store = EvalSearchStore(connection, Retrieval.SEMANTIC)
        semantic_ids = [
            item.chunk_id
            for item in semantic_store.hybrid_search(
                unit_vector(0), "unrelated terms", unfiltered, limit=2, rrf_k=60
            )
        ]
        assert set(semantic_ids) == {both_chunk, semantic_only_chunk}

        lexical_store = EvalSearchStore(connection, Retrieval.LEXICAL)
        lexical_ids = [
            item.chunk_id
            for item in lexical_store.hybrid_search(
                unit_vector(2), "Bitcoin halving", unfiltered, limit=10, rrf_k=60
            )
        ]
        assert set(lexical_ids) == {both_chunk, lexical_only_chunk}

        tsvector_store = EvalSearchStore(connection, Retrieval.HYBRID_TSVECTOR)
        ts_results = tsvector_store.hybrid_search(
            unit_vector(0), "Bitcoin halving", unfiltered, limit=10, rrf_k=60
        )
        assert ts_results[0].chunk_id == both_chunk

        for edge_query in (
            "",
            "   ",
            "!!! ??? ...",
            "don't (BTC & ETH) | ! : *",
            "C:\\notes\\halving",
        ):
            edge_results = tsvector_store.hybrid_search(
                unit_vector(0), edge_query, unfiltered, limit=10, rrf_k=60
            )
            assert future_chunk not in [item.chunk_id for item in edge_results]
            assert both_chunk in [item.chunk_id for item in edge_results]

        listed = tsvector_store.all_chunks()
        assert [chunk.source_path for chunk in listed] == [
            "journal/halving-entry.md",
            "research/macro.md",
            "thesis/btc-future.md",
            "thesis/btc.md",
        ]
