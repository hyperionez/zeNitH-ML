import argparse
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Protocol
from uuid import UUID

from ml_worker.risk.evaluate import (
    TASK,
    VAR_HORIZON,
    VAR_TASK,
    backtest_champion_var,
    evaluate_series,
    git_commit,
    model_run_records,
)
from ml_worker.risk.evaluation import HORIZONS, EvaluationError, required_days
from ml_worker.risk.forecast_hash import FORECAST_DECIMAL_PLACES
from ml_worker.risk.history import (
    BinanceKlineSource,
    HistoryError,
    KlineSource,
    UnlistedMarketError,
    backfill_asset,
    create_http_client,
    validate_asset,
)
from ml_worker.risk.models import ModelError, VolatilityModel, candidate_models
from ml_worker.risk.series import DailySeries, HourlyClose, daily_series
from ml_worker.risk.store import (
    ForecastDraft,
    HistoryStoreError,
    ModelRunRecord,
    PostgresHistoryStore,
)
from ml_worker.risk.var import VarError, ewma_standardized_residuals, estimate_var, next_alpha

RUN_AFTER_MIDNIGHT = timedelta(minutes=10)
MAX_SLEEP_SECONDS = 300.0
FAILURE_RETRY_SECONDS = 1800.0
DAY = timedelta(days=1)
MAX_FORECAST_VALUE = Decimal("1e6")
QUANTUM = Decimal(1).scaleb(-FORECAST_DECIMAL_PLACES)
EXIT_OK = 0
EXIT_ASSET_FAILED = 1
EXIT_ABORTED = 2

logger = logging.getLogger("ml_worker.risk")


class ForecastError(RuntimeError):
    pass


class ForecastStore(Protocol):
    def latest_hour(self, asset: str) -> datetime | None: ...

    def insert_bars(self, bars: Sequence[object]) -> int: ...

    def hourly_closes(self, asset: str) -> list[HourlyClose]: ...

    def insert_model_runs(self, runs: Sequence[ModelRunRecord]) -> list[UUID]: ...

    def forecast_assets(self) -> list[str]: ...

    def has_forecast(self, asset: str, valid_from: datetime) -> bool: ...

    def append_forecasts(
        self, drafts: Sequence[ForecastDraft], now: Callable[[], datetime]
    ) -> list[object]: ...


@dataclass(frozen=True)
class DailyReport:
    day: datetime
    written: tuple[str, ...]
    skipped: tuple[str, ...]
    failed: tuple[str, ...]


def forecast_day(now: datetime) -> datetime:
    if now.tzinfo is None:
        raise ForecastError("clock must be timezone aware")
    moment = now.astimezone(UTC)
    return datetime(moment.year, moment.month, moment.day, tzinfo=UTC)


def next_run_at(now: datetime) -> datetime:
    scheduled = forecast_day(now) + RUN_AFTER_MIDNIGHT
    return scheduled if now.astimezone(UTC) < scheduled else scheduled + DAY


def forecast_value(number: float) -> Decimal:
    if not math.isfinite(number) or number < 0:
        raise ForecastError(f"forecast value is not a finite non-negative number: {number!r}")
    value = Decimal(repr(float(number) + 0.0)).quantize(QUANTUM, rounding=ROUND_HALF_EVEN)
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


def _run_id(
    records: Sequence[ModelRunRecord],
    run_ids: Sequence[UUID],
    matches: Callable[[ModelRunRecord], bool],
) -> UUID:
    for record, run_id in zip(records, run_ids, strict=True):
        if matches(record):
            return run_id
    raise ForecastError("model run for a forecast target is missing")


def _level_tag(level: float) -> str:
    return f"{round(level * 100):d}"


def asset_drafts(
    series: DailySeries,
    valid_from: datetime,
    run_store: Callable[[Sequence[ModelRunRecord]], list[UUID]],
    commit: str,
) -> list[ForecastDraft]:
    if not series.days or series.days[-1] != (valid_from - DAY).date():
        raise ForecastError(f"{series.asset}: yesterday is not a complete day yet")
    results = evaluate_series(series)
    one_day = next(path for result, _, path in results if result.horizon == VAR_HORIZON)
    backtests = backtest_champion_var(series, one_day)
    var_model = f"fhs_aci_{one_day.model}"
    records = model_run_records(series, results, commit, backtests, var_model)
    run_ids = run_store(records)
    if len(run_ids) != len(records):
        raise ForecastError("model run ids do not match the records")
    drafts: list[ForecastDraft] = []
    one_day_variance = 0.0
    for result, _, _ in results:
        horizon = result.horizon
        variance = champion_model(result.champion).forecast(series, horizon)
        if horizon == VAR_HORIZON:
            one_day_variance = variance
        run_id = _run_id(
            records,
            run_ids,
            lambda record, horizon=horizon: record.task == TASK
            and record.champion
            and record.horizon_days == horizon,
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
    residuals = ewma_standardized_residuals(series.returns)
    for backtest in backtests:
        alpha = next_alpha(backtest.violations, backtest.level)
        estimate = estimate_var(residuals, one_day_variance, backtest.level, alpha)
        tag = _level_tag(backtest.level)
        run_id = _run_id(
            records,
            run_ids,
            lambda record, level=backtest.level: record.task == VAR_TASK
            and record.params.get("level") == level,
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


def run_daily(
    store: ForecastStore,
    source: KlineSource,
    now: Callable[[], datetime],
    commit: str,
    pause: Callable[[float], None] = time.sleep,
) -> DailyReport:
    valid_from = forecast_day(now())
    written: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []
    for raw_asset in store.forecast_assets():
        try:
            asset = validate_asset(raw_asset)
        except HistoryError as error:
            logger.warning("%s: %s", raw_asset, error)
            skipped.append(raw_asset)
            continue
        try:
            if store.has_forecast(asset, valid_from):
                skipped.append(asset)
                continue
            try:
                backfill_asset(asset, source, store, now, pause)
            except UnlistedMarketError as error:
                logger.warning("%s: %s", asset, error)
                skipped.append(asset)
                continue
            series = daily_series(asset, store.hourly_closes(asset))
            if len(series) < required_days(HORIZONS):
                logger.warning("%s: %d complete days, history too short", asset, len(series))
                skipped.append(asset)
                continue
            drafts = asset_drafts(series, valid_from, store.insert_model_runs, commit)
            store.append_forecasts(drafts, now)
        except (
            EvaluationError,
            ForecastError,
            HistoryError,
            HistoryStoreError,
            ModelError,
            VarError,
        ) as error:
            logger.error("%s: %s", asset, error)
            failed.append(asset)
            continue
        except Exception:
            logger.exception("%s: unexpected error", asset)
            failed.append(asset)
            continue
        logger.info("%s: %d forecasts for %s", asset, len(drafts), valid_from.date())
        written.append(asset)
    return DailyReport(valid_from, tuple(written), tuple(skipped), tuple(failed))


def _run_once(now: Callable[[], datetime]) -> int:
    try:
        store = PostgresHistoryStore.connect(os.environ.get("ML_DATABASE_URL", ""))
    except HistoryStoreError as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    try:
        with create_http_client() as client:
            report = run_daily(store, BinanceKlineSource(client), now, git_commit())
    except (ForecastError, HistoryStoreError) as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    finally:
        store.close()
    logger.info(
        "forecast day %s: written=%s skipped=%s failed=%s",
        report.day.date(),
        ",".join(report.written) or "-",
        ",".join(report.skipped) or "-",
        ",".join(report.failed) or "-",
    )
    return EXIT_ASSET_FAILED if report.failed else EXIT_OK


def run_forever(
    now: Callable[[], datetime],
    run: Callable[[], int],
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    while True:
        status = run()
        target = next_run_at(now())
        if status != EXIT_OK:
            target = min(target, now() + timedelta(seconds=FAILURE_RETRY_SECONDS))
        while (remaining := (target - now()).total_seconds()) > 0:
            sleep(min(remaining, MAX_SLEEP_SECONDS))


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    def clock() -> datetime:
        return datetime.now(UTC)

    if arguments.daemon:
        run_forever(clock, lambda: _run_once(clock))
        return EXIT_OK
    return _run_once(clock)


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ml-worker-forecast",
        description="Daily volatility and VaR forecasts for the assets listed in forecast_assets.",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="keep running and forecast every day at 00:10 UTC",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
