import argparse
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from uuid import UUID

from ml_worker.risk.anomaly import (
    MIN_ANOMALY_DAYS,
    AnomalyError,
    MarketAnomalyDraft,
    anomaly_model_run,
    detect_daily_market_anomalies,
    ewma_forecast_variances,
    signal_methods,
)
from ml_worker.risk.covariance import (
    FHS_DIRECT,
    METHODS,
    CorrelationSnapshotDraft,
    CovarianceError,
    align_core,
    forecast_daily_correlation,
)
from ml_worker.risk.covariance_eval import (
    covariance_model_runs,
    evaluate_covariance_models,
)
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
from ml_worker.risk.forecast_drafts import (
    MAX_FORECAST_VALUE,
    SHORT_HISTORY_MIN_DAYS,
    SHORT_HISTORY_MODEL,
    SHORT_HISTORY_VAR_MODEL,
    champion_model,
    champion_variance,
    fallback_record,
    forecast_value,
    level_tag,
    run_id_for,
    short_history_drafts,
    store_one,
)
from ml_worker.risk.forecast_types import (
    DAY,
    EXIT_ABORTED,
    EXIT_ASSET_FAILED,
    EXIT_OK,
    FAILURE_RETRY_SECONDS,
    MAX_SLEEP_SECONDS,
    DailyReport,
    ForecastError,
    ForecastStore,
    forecast_day,
    next_run_at,
    run_forever,
)
from ml_worker.risk.foundation import (
    CHRONOS3_TINY_MODEL,
    CachedChronosLoader,
    ChronosLoader,
    FoundationSettings,
    chronos_loader_from_settings,
)
from ml_worker.risk.history import (
    BinanceKlineSource,
    HistoryError,
    KlineSource,
    UnlistedMarketError,
    backfill_asset,
    create_http_client,
    validate_asset,
)
from ml_worker.risk.models import (
    ModelError,
    VolatilityModel,
)
from ml_worker.risk.regime import METHODS as REGIME_METHODS
from ml_worker.risk.regime import (
    REGIME_ASSET,
    RegimeSnapshotDraft,
    evaluate_regime_models,
    is_real_number,
    regime_model_runs,
    regime_snapshot,
)
from ml_worker.risk.series import DailySeries, daily_series
from ml_worker.risk.store import (
    ForecastDraft,
    HistoryStoreError,
    ModelRunRecord,
    PostgresHistoryStore,
)
from ml_worker.risk.var import (
    VarError,
    estimate_var,
    ewma_standardized_residuals,
    next_alpha,
)

COVARIANCE_CHAMPION_MAX_AGE = timedelta(days=7)
REGIME_CHAMPION_MAX_AGE = timedelta(days=7)
ANOMALY_RUN_MAX_AGE = timedelta(days=7)

__all__ = [
    "ANOMALY_RUN_MAX_AGE",
    "COVARIANCE_CHAMPION_MAX_AGE",
    "DAY",
    "EXIT_ABORTED",
    "EXIT_ASSET_FAILED",
    "EXIT_OK",
    "FAILURE_RETRY_SECONDS",
    "MAX_FORECAST_VALUE",
    "MAX_SLEEP_SECONDS",
    "REGIME_CHAMPION_MAX_AGE",
    "SHORT_HISTORY_MIN_DAYS",
    "SHORT_HISTORY_MODEL",
    "SHORT_HISTORY_VAR_MODEL",
    "ForecastError",
    "anomaly_step",
    "asset_drafts",
    "champion_model",
    "correlation_step",
    "forecast_day",
    "forecast_value",
    "main",
    "next_run_at",
    "regime_step",
    "run_daily",
    "run_forever",
    "short_history_drafts",
]

logger = logging.getLogger("ml_worker.risk")


def asset_drafts(
    series: DailySeries,
    valid_from: datetime,
    run_store: Callable[[Sequence[ModelRunRecord]], list[UUID]],
    commit: str,
    chronos_loader: ChronosLoader | None = None,
    chronos_revision: str | None = None,
) -> list[ForecastDraft]:
    if not series.days or series.days[-1] != (valid_from - DAY).date():
        raise ForecastError(f"{series.asset}: yesterday is not a complete day yet")
    if chronos_loader is None:
        results = evaluate_series(series)
    elif chronos_revision is None:
        results = evaluate_series(series, chronos_loader=chronos_loader)
    else:
        results = evaluate_series(
            series, chronos_loader=chronos_loader, chronos_revision=chronos_revision
        )
    one_day = next(path for result, _, path in results if result.horizon == VAR_HORIZON)
    backtests = backtest_champion_var(series, one_day)
    var_model = f"fhs_aci_{one_day.model}"
    records = model_run_records(series, results, commit, backtests, var_model)
    run_ids = run_store(records)
    if len(run_ids) != len(records):
        raise ForecastError("model run ids do not match the records")
    drafts: list[ForecastDraft] = []
    one_day_variance = 0.0
    var_fallback: tuple[VolatilityModel, str] | None = None
    for result, params, path in results:
        horizon = result.horizon
        variance, fallback, reason = champion_variance(
            series, result.champion, params, path, horizon
        )
        if fallback is None:
            run_id = run_id_for(
                records,
                run_ids,
                lambda record, horizon=horizon: (
                    record.task == TASK
                    and record.champion
                    and record.horizon_days == horizon
                ),
            )
        else:
            run_id = store_one(
                run_store,
                fallback_record(
                    series,
                    commit,
                    TASK,
                    fallback.name,
                    horizon,
                    fallback.params(),
                    CHRONOS3_TINY_MODEL,
                    reason,
                ),
            )
        if horizon == VAR_HORIZON:
            one_day_variance = variance
            if fallback is not None:
                var_fallback = (fallback, reason)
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
        tag = level_tag(backtest.level)
        if var_fallback is None:
            run_id = run_id_for(
                records,
                run_ids,
                lambda record, level=backtest.level: (
                    record.task == VAR_TASK and record.params.get("level") == level
                ),
            )
        else:
            fallback, reason = var_fallback
            var_params = next(
                record.params
                for record in records
                if record.task == VAR_TASK
                and record.params.get("level") == backtest.level
            )
            run_id = store_one(
                run_store,
                fallback_record(
                    series,
                    commit,
                    VAR_TASK,
                    f"fhs_aci_{fallback.name}",
                    VAR_HORIZON,
                    var_params,
                    var_model,
                    reason,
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


def run_daily(
    store: ForecastStore,
    source: KlineSource,
    now: Callable[[], datetime],
    commit: str,
    pause: Callable[[float], None] = time.sleep,
    chronos_loader: ChronosLoader | None = None,
    chronos_revision: str | None = None,
) -> DailyReport:
    try:
        return _run_daily(
            store, source, now, commit, pause, chronos_loader, chronos_revision
        )
    finally:
        close = getattr(chronos_loader, "close", None)
        if callable(close):
            close()


def _run_daily(
    store: ForecastStore,
    source: KlineSource,
    now: Callable[[], datetime],
    commit: str,
    pause: Callable[[float], None],
    chronos_loader: ChronosLoader | None,
    chronos_revision: str | None,
) -> DailyReport:
    valid_from = forecast_day(now())
    written: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []
    market_assets: set[str] = set()
    for raw_asset in store.forecast_assets():
        try:
            asset = validate_asset(raw_asset)
        except HistoryError as error:
            logger.warning("%s: %s", raw_asset, error)
            skipped.append(raw_asset)
            continue
        try:
            if store.has_forecast(asset, valid_from):
                market_assets.add(asset)
                skipped.append(asset)
                continue
            try:
                backfill_asset(asset, source, store, now, pause)
            except UnlistedMarketError as error:
                logger.warning("%s: %s", asset, error)
                skipped.append(asset)
                continue
            market_assets.add(asset)
            series = daily_series(asset, store.hourly_closes(asset))
            if len(series) < SHORT_HISTORY_MIN_DAYS:
                logger.warning(
                    "%s: %d complete days, history too short", asset, len(series)
                )
                skipped.append(asset)
                continue
            if len(series) < required_days(HORIZONS):
                drafts = short_history_drafts(
                    series, valid_from, store.insert_model_runs, commit
                )
            else:
                drafts = (
                    asset_drafts(series, valid_from, store.insert_model_runs, commit)
                    if chronos_loader is None
                    else asset_drafts(
                        series,
                        valid_from,
                        store.insert_model_runs,
                        commit,
                        chronos_loader=chronos_loader,
                        chronos_revision=chronos_revision,
                    )
                )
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
    try:
        correlation_step(store, valid_from, now, commit)
    except Exception:
        logger.exception("correlation snapshot for %s failed", valid_from.date())
    try:
        regime_step(store, source, valid_from, now, commit, pause)
        market_assets.add(REGIME_ASSET)
    except Exception:
        logger.exception("regime snapshot for %s failed", valid_from.date())
    try:
        anomaly_step(store, sorted(market_assets), valid_from, now, commit)
    except Exception:
        logger.exception("market anomalies for %s failed", valid_from.date())
    return DailyReport(valid_from, tuple(written), tuple(skipped), tuple(failed))


def regime_step(
    store: ForecastStore,
    source: KlineSource,
    valid_from: datetime,
    now: Callable[[], datetime],
    commit: str,
    pause: Callable[[float], None] = time.sleep,
) -> RegimeSnapshotDraft | None:
    as_of_date = valid_from.date()
    if store.has_regime_snapshot(REGIME_ASSET, as_of_date):
        return None
    backfill_asset(REGIME_ASSET, source, store, now, pause)
    series = daily_series(REGIME_ASSET, store.hourly_closes(REGIME_ASSET))
    if not series.days or series.days[-1] != (valid_from - DAY).date():
        logger.warning(
            "regime snapshot skipped: %s has no complete day for yesterday",
            REGIME_ASSET,
        )
        return None
    champion = store.latest_regime_champion(REGIME_ASSET)
    if champion is None or now() - champion.created_at > REGIME_CHAMPION_MAX_AGE:
        result = evaluate_regime_models(series)
        records = regime_model_runs(result, commit)
        run_ids = store.insert_model_runs(records)
        if len(run_ids) != len(records):
            raise ForecastError("model run ids do not match the records")
        index = REGIME_METHODS.index(result.champion)
        run_id, params = run_ids[index], records[index].params
    else:
        run_id, params = champion.run_id, champion.params
    draft = regime_snapshot(series, params, as_of_date, run_id)
    store.insert_regime_snapshot(draft)
    logger.info(
        "regime snapshot %s: %s %s stress_prob=%.3f",
        as_of_date,
        draft.method,
        draft.state_label,
        draft.stress_prob,
    )
    return draft


def anomaly_step(
    store: ForecastStore,
    assets: Sequence[str],
    valid_from: datetime,
    now: Callable[[], datetime],
    commit: str,
) -> list[MarketAnomalyDraft]:
    day = (valid_from - DAY).date()
    found: list[MarketAnomalyDraft] = []
    for asset in assets:
        try:
            series = daily_series(asset, store.hourly_closes(asset))
            if len(series) < MIN_ANOMALY_DAYS or series.days[-1] != day:
                continue
            run = store.latest_anomaly_run(asset)
            if run is None or now() - run.created_at > ANOMALY_RUN_MAX_AGE:
                record = anomaly_model_run(series, commit)
                run_ids = store.insert_model_runs([record])
                if len(run_ids) != 1:
                    raise ForecastError("model run ids do not match the records")
                run_id, params = run_ids[0], record.params
            else:
                run_id, params = run.run_id, run.params
            variances = ewma_forecast_variances(series.returns)
            drafts = detect_daily_market_anomalies(
                series, variances, day, run_id, signal_methods(params)
            )
            store.insert_market_anomalies(drafts)
        except (AnomalyError, ForecastError, HistoryStoreError) as error:
            logger.error("%s: market anomalies failed: %s", asset, error)
            continue
        except Exception:
            logger.exception("%s: market anomalies failed", asset)
            continue
        if drafts:
            logger.info("%s: %d market anomalies for %s", asset, len(drafts), day)
        found.extend(drafts)
    return found


def _float_pair(params: dict[str, object]) -> tuple[float, float] | None:
    first, second = params.get("dcc_a"), params.get("dcc_b")
    if is_real_number(first) and is_real_number(second):
        return float(first), float(second)
    return None


def correlation_step(
    store: ForecastStore, valid_from: datetime, now: Callable[[], datetime], commit: str
) -> CorrelationSnapshotDraft | None:
    as_of_date = valid_from.date()
    if store.has_correlation_snapshot(as_of_date):
        return None
    yesterday = (valid_from - DAY).date()
    series_map = {}
    hourly_map = {}
    for raw_asset in store.forecast_assets():
        try:
            asset = validate_asset(raw_asset)
        except HistoryError:
            continue
        bars = store.hourly_closes(asset)
        series = daily_series(asset, bars)
        if series.days and series.days[-1] == yesterday:
            series_map[asset] = series
            hourly_map[asset] = bars
    try:
        core = align_core(series_map)
    except CovarianceError as error:
        logger.warning("correlation snapshot skipped: %s", error)
        return None
    champion = store.latest_covariance_champion()
    stale = (
        champion is None
        or now() - champion.created_at > COVARIANCE_CHAMPION_MAX_AGE
        or champion.params.get("core_assets") != list(core.assets)
    )
    if champion is None or stale:
        result = evaluate_covariance_models(series_map, hourly_map)
        run_ids = store.insert_model_runs(covariance_model_runs(result, commit))
        method = result.champion
        fhs_mode = result.fhs_mode
        dcc_parameters = result.dcc_parameters
        run_id = run_ids[METHODS.index(result.champion)]
    else:
        method = champion.model
        mode = champion.params.get("fhs_mode")
        fhs_mode = mode if isinstance(mode, str) else FHS_DIRECT
        dcc_parameters = _float_pair(champion.params)
        run_id = champion.run_id
    draft = forecast_daily_correlation(
        series_map, method, fhs_mode, as_of_date, run_id, dcc_parameters
    )
    store.insert_correlation_snapshot(draft)
    logger.info(
        "correlation snapshot %s: %s, %d assets, fhs_mode=%s",
        as_of_date,
        draft.method,
        len(draft.assets),
        draft.metadata.get("fhs_mode"),
    )
    return draft


def _run_once(now: Callable[[], datetime]) -> int:
    try:
        settings = FoundationSettings.from_environment()
    except ModelError as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    try:
        store = PostgresHistoryStore.connect(os.environ.get("ML_DATABASE_URL", ""))
    except HistoryStoreError as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    loader: CachedChronosLoader | None = chronos_loader_from_settings(settings)
    try:
        with create_http_client() as client:
            report = run_daily(
                store,
                BinanceKlineSource(client),
                now,
                git_commit(),
                chronos_loader=loader,
                chronos_revision=settings.revision,
            )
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
