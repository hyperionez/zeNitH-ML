import logging
import math
from collections.abc import Callable, Sequence
from datetime import datetime
from decimal import ROUND_HALF_EVEN, Decimal
from uuid import UUID

from ml_worker.risk.evaluate import CLASSICAL_MODELS, TASK, VAR_HORIZON, VAR_TASK
from ml_worker.risk.evaluation import HORIZONS, required_days
from ml_worker.risk.forecast_hash import FORECAST_DECIMAL_PLACES
from ml_worker.risk.forecast_types import DAY, ForecastError
from ml_worker.risk.foundation import CHRONOS3_TINY_MODEL
from ml_worker.risk.models import (
    EwmaModel,
    ModelError,
    VolatilityModel,
    candidate_models,
)
from ml_worker.risk.series import DailySeries
from ml_worker.risk.store import ForecastDraft, ModelRunRecord
from ml_worker.risk.var import (
    LEVELS,
    MIN_RESIDUALS,
    estimate_var,
    ewma_standardized_residuals,
)

MAX_FORECAST_VALUE = Decimal("1e6")
QUANTUM = Decimal(1).scaleb(-FORECAST_DECIMAL_PLACES)
SHORT_HISTORY_MIN_DAYS = 60
SHORT_HISTORY_MODEL = "ewma_short_history"
SHORT_HISTORY_VAR_MODEL = f"fhs_{SHORT_HISTORY_MODEL}"

logger = logging.getLogger("ml_worker.risk")


def forecast_value(number: float) -> Decimal:
    if not math.isfinite(number) or number < 0:
        raise ForecastError(
            f"forecast value is not a finite non-negative number: {number!r}"
        )
    value = Decimal(repr(float(number) + 0.0)).quantize(
        QUANTUM, rounding=ROUND_HALF_EVEN
    )
    if value.is_zero():
        value = Decimal(0).quantize(QUANTUM)
    if value >= MAX_FORECAST_VALUE:
        raise ForecastError("forecast value is out of range")
    return value


def champion_model(name: str) -> VolatilityModel:
    for model in candidate_models():
        if model.name == name:
            return model
    raise ForecastError(f"unknown champion model {name!r}")


def run_id_for(
    records: Sequence[ModelRunRecord],
    run_ids: Sequence[UUID],
    matches: Callable[[ModelRunRecord], bool],
) -> UUID:
    for record, run_id in zip(records, run_ids, strict=True):
        if matches(record):
            return run_id
    raise ForecastError("model run for a forecast target is missing")


def level_tag(level: float) -> str:
    return f"{round(level * 100):d}"


def fallback_record(
    series: DailySeries,
    commit: str,
    task: str,
    model: str,
    horizon: int,
    params: dict[str, object],
    source: str,
    reason: str,
) -> ModelRunRecord:
    return ModelRunRecord(
        task=task,
        model=model,
        asset=series.asset,
        horizon_days=horizon,
        params={**params, "fallback_from": source, "fallback_reason": reason},
        data_snapshot=series.snapshot_hash(),
        git_commit=commit,
        metrics={
            "first_day": series.days[0].isoformat(),
            "last_day": series.days[-1].isoformat(),
        },
        champion=False,
    )


def store_one(
    run_store: Callable[[Sequence[ModelRunRecord]], list[UUID]], record: ModelRunRecord
) -> UUID:
    run_ids = run_store([record])
    if len(run_ids) != 1:
        raise ForecastError("model run ids do not match the records")
    return run_ids[0]


def _writable_variance(value: object) -> bool:
    if not isinstance(value, float) or not math.isfinite(value) or value <= 0:
        return False
    try:
        forecast_value(math.sqrt(value))
    except ForecastError:
        return False
    return True


def champion_variance(
    series: DailySeries,
    champion: str,
    params: dict[str, dict[str, object]],
    path: object,
    horizon: int,
) -> tuple[float, VolatilityModel | None, str]:
    if champion != CHRONOS3_TINY_MODEL:
        return champion_model(champion).forecast(series, horizon), None, ""
    live = getattr(path, "live_variance", None)
    if _writable_variance(live):
        return live, None, ""
    reason = ModelError.__name__
    configured = params.get(CHRONOS3_TINY_MODEL, {}).get("fallback_model")
    fallback_name = configured if configured in CLASSICAL_MODELS else "ewma"
    logger.warning(
        "%s h=%d: %s failed (%s); falling back to %s",
        series.asset,
        horizon,
        CHRONOS3_TINY_MODEL,
        reason,
        fallback_name,
    )
    model = champion_model(fallback_name)
    try:
        return model.forecast(series, horizon), model, reason
    except ModelError:
        model = EwmaModel()
        return model.forecast(series, horizon), model, reason


def short_history_drafts(
    series: DailySeries,
    valid_from: datetime,
    run_store: Callable[[Sequence[ModelRunRecord]], list[UUID]],
    commit: str,
) -> list[ForecastDraft]:
    if not series.days or series.days[-1] != (valid_from - DAY).date():
        raise ForecastError(f"{series.asset}: yesterday is not a complete day yet")
    if len(series) < SHORT_HISTORY_MIN_DAYS:
        raise ForecastError(
            f"{series.asset}: history is shorter than {SHORT_HISTORY_MIN_DAYS} days"
        )
    model = EwmaModel()
    variances = {horizon: model.forecast(series, horizon) for horizon in HORIZONS}
    residuals = ewma_standardized_residuals(series.returns)
    levels = LEVELS if len(residuals) >= MIN_RESIDUALS else ()
    snapshot = series.snapshot_hash()
    metrics: dict[str, object] = {
        "days": len(series),
        "first_day": series.days[0].isoformat(),
        "last_day": series.days[-1].isoformat(),
        "walk_forward_days": required_days(HORIZONS),
    }
    records = [
        ModelRunRecord(
            task=TASK,
            model=SHORT_HISTORY_MODEL,
            asset=series.asset,
            horizon_days=horizon,
            params=model.params(),
            data_snapshot=snapshot,
            git_commit=commit,
            metrics=metrics,
            champion=True,
        )
        for horizon in HORIZONS
    ]
    records.extend(
        ModelRunRecord(
            task=VAR_TASK,
            model=SHORT_HISTORY_VAR_MODEL,
            asset=series.asset,
            horizon_days=VAR_HORIZON,
            params={
                "method": "filtered_historical_simulation",
                "residual_filter": "ewma",
                "level": level,
            },
            data_snapshot=snapshot,
            git_commit=commit,
            metrics={**metrics, "residuals": len(residuals)},
            champion=True,
        )
        for level in levels
    )
    run_ids = run_store(records)
    if len(run_ids) != len(records):
        raise ForecastError("model run ids do not match the records")
    drafts: list[ForecastDraft] = []
    for horizon, variance in variances.items():
        run_id = run_id_for(
            records,
            run_ids,
            lambda record, horizon=horizon: (
                record.task == TASK and record.horizon_days == horizon
            ),
        )
        drafts.append(
            ForecastDraft(
                asset=series.asset,
                target=f"vol_{horizon}d",
                value=forecast_value(math.sqrt(variance)),
                model_run_id=run_id,
                valid_from=valid_from,
                valid_to=valid_from + horizon * DAY,
            )
        )
    for level in levels:
        estimate = estimate_var(residuals, variances[VAR_HORIZON], level)
        tag = level_tag(level)
        run_id = run_id_for(
            records,
            run_ids,
            lambda record, level=level: (
                record.task == VAR_TASK and record.params.get("level") == level
            ),
        )
        for target, value in (
            (f"var_{tag}_1d", estimate.value_at_risk),
            (f"es_{tag}_1d", estimate.expected_shortfall),
        ):
            drafts.append(
                ForecastDraft(
                    asset=series.asset,
                    target=target,
                    value=forecast_value(value),
                    model_run_id=run_id,
                    valid_from=valid_from,
                    valid_to=valid_from + VAR_HORIZON * DAY,
                )
            )
    return drafts
