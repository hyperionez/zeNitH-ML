import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ml_worker.rag.agent import MIN_GOOD_CHUNKS
from rag_eval.dataset import Category, Question

RECALL_DEPTH = 5
RECIPROCAL_RANK_DEPTH = 10
FOLD_COUNT = 5
THRESHOLD_GRID = tuple(round(step * 0.05, 2) for step in range(1, 20))


@dataclass(frozen=True)
class ScoredRecord:
    question: Question
    status: str | None
    evidence_ranks: tuple[tuple[int, ...], ...]
    candidate_scores: tuple[float, ...]
    lookahead_count: int
    total_ms: int
    attempts: int


@dataclass(frozen=True)
class VariantMetrics:
    variant: str
    answerable: int
    recall_at_5: float
    reciprocal_rank: float
    hit_at_1: float
    status_accuracy: float | None
    lookahead_violations: int
    latency_p50_ms: int
    latency_p95_ms: int
    mean_attempts: float
    recall_by_category: Mapping[str, float]


@dataclass(frozen=True)
class ThresholdPoint:
    threshold: float
    balanced_accuracy: float
    true_positive_rate: float
    true_negative_rate: float


@dataclass(frozen=True)
class FoldResult:
    fold: int
    chosen_threshold: float
    held_out_score: float
    held_out_questions: int


@dataclass(frozen=True)
class Calibration:
    curve: tuple[ThresholdPoint, ...]
    folds: tuple[FoldResult, ...]
    mean_held_out_score: float
    current_threshold: float
    current_score: float


def recall_at(record: ScoredRecord, depth: int) -> float:
    total = len(record.question.evidence)
    if total == 0:
        return 0.0
    covered: set[int] = set()
    for matches in record.evidence_ranks[:depth]:
        covered.update(matches)
    return len(covered) / total


def reciprocal_rank(record: ScoredRecord, depth: int) -> float:
    for position, matches in enumerate(record.evidence_ranks[:depth], start=1):
        if matches:
            return 1.0 / position
    return 0.0


def status_correct(record: ScoredRecord) -> bool | None:
    if record.status is None:
        return None
    return (record.status == "ok") == record.question.answerable


def percentile(values: Sequence[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    position = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[position]


def variant_metrics(variant: str, records: Sequence[ScoredRecord]) -> VariantMetrics:
    answerable = [record for record in records if record.question.answerable]
    judged = [
        verdict
        for verdict in (status_correct(record) for record in records)
        if verdict is not None
    ]
    by_category: dict[str, float] = {}
    for category in Category:
        members = [
            record for record in answerable if record.question.category is category
        ]
        if members:
            by_category[category.value] = _mean(
                [recall_at(record, RECALL_DEPTH) for record in members]
            )
    latencies = [record.total_ms for record in records]
    return VariantMetrics(
        variant=variant,
        answerable=len(answerable),
        recall_at_5=_mean([recall_at(record, RECALL_DEPTH) for record in answerable]),
        reciprocal_rank=_mean(
            [reciprocal_rank(record, RECIPROCAL_RANK_DEPTH) for record in answerable]
        ),
        hit_at_1=_mean(
            [1.0 if reciprocal_rank(record, 1) else 0.0 for record in answerable]
        ),
        status_accuracy=(
            None
            if not judged
            else sum(1 for verdict in judged if verdict) / len(judged)
        ),
        lookahead_violations=sum(record.lookahead_count for record in records),
        latency_p50_ms=percentile(latencies, 0.5),
        latency_p95_ms=percentile(latencies, 0.95),
        mean_attempts=_mean([float(record.attempts) for record in records]),
        recall_by_category=by_category,
    )


def predicts_ok(scores: Sequence[float], threshold: float) -> bool:
    return sum(1 for score in scores if score >= threshold) >= MIN_GOOD_CHUNKS


def threshold_point(
    records: Sequence[ScoredRecord], threshold: float
) -> ThresholdPoint:
    positives = [record for record in records if record.question.answerable]
    negatives = [record for record in records if not record.question.answerable]
    true_positive = sum(
        1 for record in positives if predicts_ok(record.candidate_scores, threshold)
    )
    true_negative = sum(
        1 for record in negatives if not predicts_ok(record.candidate_scores, threshold)
    )
    positive_rate = true_positive / len(positives) if positives else math.nan
    negative_rate = true_negative / len(negatives) if negatives else math.nan
    if positives and negatives:
        score = (positive_rate + negative_rate) / 2
    else:
        score = (true_positive + true_negative) / len(records) if records else 0.0
    return ThresholdPoint(
        threshold=threshold,
        balanced_accuracy=score,
        true_positive_rate=positive_rate,
        true_negative_rate=negative_rate,
    )


def calibrate(records: Sequence[ScoredRecord], current_threshold: float) -> Calibration:
    ordered = sorted(records, key=lambda record: record.question.question_id)
    curve = tuple(threshold_point(ordered, threshold) for threshold in THRESHOLD_GRID)
    folds: list[FoldResult] = []
    for fold in range(FOLD_COUNT):
        held_out = [
            record for index, record in enumerate(ordered) if index % FOLD_COUNT == fold
        ]
        training = [
            record for index, record in enumerate(ordered) if index % FOLD_COUNT != fold
        ]
        if not held_out or not training:
            continue
        chosen = _best_threshold(training, current_threshold)
        folds.append(
            FoldResult(
                fold=fold + 1,
                chosen_threshold=chosen,
                held_out_score=threshold_point(held_out, chosen).balanced_accuracy,
                held_out_questions=len(held_out),
            )
        )
    return Calibration(
        curve=curve,
        folds=tuple(folds),
        mean_held_out_score=_mean([fold.held_out_score for fold in folds]),
        current_threshold=current_threshold,
        current_score=threshold_point(ordered, current_threshold).balanced_accuracy,
    )


def _best_threshold(records: Sequence[ScoredRecord], current: float) -> float:
    return max(
        THRESHOLD_GRID,
        key=lambda threshold: (
            threshold_point(records, threshold).balanced_accuracy,
            -abs(threshold - current),
        ),
    )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
