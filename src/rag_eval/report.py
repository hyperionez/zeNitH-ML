import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from rag_eval.answers import AnswerMode
from rag_eval.dataset import Question
from rag_eval.metrics import (
    Calibration,
    ScoredRecord,
    VariantMetrics,
    calibrate,
    percentile,
    variant_metrics,
)
from rag_eval.variants import VARIANTS_BY_KEY

CALIBRATION_VARIANT = "B"


class ReportError(ValueError):
    pass


def read_jsonl(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for number, line in enumerate(_read_text(path).splitlines(), 1):
        if not line.strip():
            continue
        record = _parse_json(line, f"{path.name}:{number}")
        if not isinstance(record, dict):
            raise ReportError(f"{path.name}:{number} is not a JSON object")
        records.append(record)
    return records


def read_json_object(path: Path) -> dict[str, object]:
    record = _parse_json(_read_text(path), path.name)
    if not isinstance(record, dict):
        raise ReportError(f"{path.name} is not a JSON object")
    return record


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ReportError(f"{path.name} is missing") from error
    except UnicodeDecodeError as error:
        raise ReportError(f"{path.name} is not UTF-8 text") from error


def _parse_json(text: str, where: str) -> object:
    try:
        return json.loads(text)
    except ValueError as error:
        raise ReportError(f"{where} is not valid JSON") from error


def scored_records(
    raw: Iterable[Mapping[str, object]], questions: Mapping[str, Question]
) -> dict[str, list[ScoredRecord]]:
    grouped: dict[str, list[ScoredRecord]] = {}
    for record in raw:
        question = questions.get(str(record.get("question_id")))
        if question is None:
            raise ReportError(
                f"result names unknown question {record.get('question_id')}"
            )
        ranked = record.get("ranked")
        timings = record.get("timings")
        scores = record.get("candidate_scores")
        if not (
            isinstance(ranked, list)
            and isinstance(timings, dict)
            and isinstance(scores, list)
        ):
            raise ReportError(
                f"result for {question.question_id} has an unexpected shape"
            )
        total_ms = timings.get("total_ms")
        attempts = record.get("attempts")
        status = record.get("status")
        grouped.setdefault(str(record.get("variant")), []).append(
            ScoredRecord(
                question=question,
                status=status if isinstance(status, str) else None,
                evidence_ranks=tuple(
                    tuple(int(index) for index in chunk.get("evidence", []))
                    for chunk in ranked
                    if isinstance(chunk, dict)
                ),
                candidate_scores=tuple(float(score) for score in scores),
                lookahead_count=sum(
                    1
                    for chunk in ranked
                    if isinstance(chunk, dict) and chunk.get("lookahead")
                ),
                total_ms=total_ms if isinstance(total_ms, int) else 0,
                attempts=attempts if isinstance(attempts, int) else 0,
            )
        )
    return grouped


def answer_summary(raw: Sequence[Mapping[str, object]]) -> dict[str, dict[str, object]]:
    summary: dict[str, dict[str, object]] = {}
    for mode in AnswerMode:
        rows = [row for row in raw if row.get("mode") == mode.value]
        graded = [row for row in rows if isinstance(row.get("correct"), bool)]
        grounded = [row for row in rows if isinstance(row.get("grounded"), bool)]
        sizes = [
            value
            for value in (row.get("input_characters") for row in rows)
            if isinstance(value, int)
        ]
        times = [
            value
            for value in (row.get("answer_ms") for row in rows if not row.get("error"))
            if isinstance(value, int)
        ]
        summary[mode.value] = {
            "answers": len(rows),
            "errors": sum(1 for row in rows if row.get("error")),
            "correct_rate": _rate(graded, "correct"),
            "grounded_rate": _rate(grounded, "grounded"),
            "mean_input_characters": round(sum(sizes) / len(sizes)) if sizes else 0,
            "answer_p50_ms": percentile(times, 0.5),
            "answer_p95_ms": percentile(times, 0.95),
        }
    return summary


def build_summary(
    manifest: Mapping[str, object],
    metrics: Sequence[VariantMetrics],
    calibration: Calibration | None,
    answers: Mapping[str, Mapping[str, object]] | None,
) -> dict[str, object]:
    return {
        key: _finite(value)
        for key, value in {
            "manifest": dict(manifest),
            "variants": [asdict(item) for item in metrics],
            "calibration": None if calibration is None else asdict(calibration),
            "answers": None if answers is None else dict(answers),
        }.items()
    }


def evaluate(
    manifest: Mapping[str, object],
    retrieval: Sequence[Mapping[str, object]],
    answers: Sequence[Mapping[str, object]] | None,
    questions: Sequence[Question],
    threshold: float,
) -> tuple[dict[str, object], str]:
    by_id = {question.question_id: question for question in questions}
    grouped = scored_records(retrieval, by_id)
    metrics = [
        variant_metrics(key, grouped[key]) for key in sorted(grouped) if grouped[key]
    ]
    calibration = (
        calibrate(grouped[CALIBRATION_VARIANT], threshold)
        if grouped.get(CALIBRATION_VARIANT)
        else None
    )
    answer_rows = None if answers is None else answer_summary(answers)
    summary = build_summary(manifest, metrics, calibration, answer_rows)
    return summary, render_markdown(manifest, metrics, calibration, answer_rows)


def render_markdown(
    manifest: Mapping[str, object],
    metrics: Sequence[VariantMetrics],
    calibration: Calibration | None,
    answers: Mapping[str, Mapping[str, object]] | None,
) -> str:
    lines = ["# RAG evaluation", ""]
    for key in (
        "run_id",
        "started_at",
        "questions",
        "corpus_sha256",
        "questions_sha256",
    ):
        if key in manifest:
            lines.append(f"- {key}: {manifest[key]}")
    lines += ["", "## Retrieval", ""]
    lines.append(
        "| Variant | recall@5 | MRR@10 | hit@1 | status accuracy | lookahead | "
        "p50 ms | p95 ms | attempts |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for item in metrics:
        variant = VARIANTS_BY_KEY.get(item.variant)
        name = item.variant if variant is None else f"{item.variant} {variant.label}"
        lines.append(
            f"| {name} | {item.recall_at_5:.3f} | {item.reciprocal_rank:.3f} | "
            f"{item.hit_at_1:.3f} | {_optional(item.status_accuracy)} | "
            f"{item.lookahead_violations} | {item.latency_p50_ms} | "
            f"{item.latency_p95_ms} | {item.mean_attempts:.2f} |"
        )
    categories = sorted({name for item in metrics for name in item.recall_by_category})
    if categories:
        lines += ["", "## recall@5 by category", ""]
        lines.append("| Variant | " + " | ".join(categories) + " |")
        lines.append("|---" * (len(categories) + 1) + "|")
        for item in metrics:
            cells = [
                _optional(item.recall_by_category.get(category))
                for category in categories
            ]
            lines.append(f"| {item.variant} | " + " | ".join(cells) + " |")
    if calibration is not None:
        lines += ["", f"## Threshold calibration (variant {CALIBRATION_VARIANT})", ""]
        lines.append(
            f"Current threshold {calibration.current_threshold:.2f}: balanced accuracy "
            f"{calibration.current_score:.3f}. Five-fold held-out mean: "
            f"{calibration.mean_held_out_score:.3f}."
        )
        lines += [
            "",
            "| Fold | chosen threshold | held-out balanced accuracy | questions |",
        ]
        lines.append("|---|---|---|---|")
        for fold in calibration.folds:
            lines.append(
                f"| {fold.fold} | {fold.chosen_threshold:.2f} | "
                f"{fold.held_out_score:.3f} | {fold.held_out_questions} |"
            )
        lines += [
            "",
            "| Threshold | balanced accuracy | answerable kept | unanswerable refused |",
        ]
        lines.append("|---|---|---|---|")
        for point in calibration.curve:
            lines.append(
                f"| {point.threshold:.2f} | {point.balanced_accuracy:.3f} | "
                f"{_optional(point.true_positive_rate)} | "
                f"{_optional(point.true_negative_rate)} |"
            )
    if answers is not None:
        lines += ["", "## Answers: RAG vs long context", ""]
        lines.append(
            "| Mode | answers | errors | correct | grounded | mean input chars | "
            "p50 ms | p95 ms |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for mode, row in answers.items():
            lines.append(
                f"| {mode} | {row['answers']} | {row['errors']} | "
                f"{_optional(row['correct_rate'])} | {_optional(row['grounded_rate'])} | "
                f"{row['mean_input_characters']} | {row['answer_p50_ms']} | "
                f"{row['answer_p95_ms']} |"
            )
    lines.append("")
    return "\n".join(lines)


def _rate(rows: Sequence[Mapping[str, object]], key: str) -> float | None:
    if not rows:
        return None
    return sum(1 for row in rows if row.get(key) is True) / len(rows)


def _optional(value: object) -> str:
    if isinstance(value, float) and math.isfinite(value):
        return f"{value:.3f}"
    return "n/a"


def _finite(value: object) -> object:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value
