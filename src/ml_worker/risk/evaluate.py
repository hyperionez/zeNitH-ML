import argparse
import logging
import os
import re
import sys
from collections.abc import Callable, Sequence

from ml_worker.risk.evaluation import (
    HORIZONS,
    EvaluationError,
    ForecastPath,
    HorizonResult,
    required_days,
    score_paths,
    walk_forward,
)
from ml_worker.risk.history import HistoryError, validate_asset
from ml_worker.risk.models import VolatilityModel, candidate_models
from ml_worker.risk.series import DailySeries, daily_series
from ml_worker.risk.store import HistoryStoreError, ModelRunRecord, PostgresHistoryStore
from ml_worker.risk.var import ACI_GAMMA, LEVELS, VarBacktest, VarError, backtest_var

TASK = "vol"
VAR_TASK = "var"
VAR_HORIZON = 1
EXIT_OK = 0
EXIT_ASSET_FAILED = 1
EXIT_ABORTED = 2
GIT_COMMIT_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}")
DEFAULT_GIT_COMMIT = "local"

logger = logging.getLogger("ml_worker.risk")


def git_commit(environment: dict[str, str] | None = None) -> str:
    source = os.environ if environment is None else environment
    value = source.get("ML_GIT_COMMIT", "").strip()
    return value if GIT_COMMIT_PATTERN.fullmatch(value) else DEFAULT_GIT_COMMIT


def evaluate_series(
    series: DailySeries,
    models: Callable[[], Sequence[VolatilityModel]] = candidate_models,
    horizons: Sequence[int] = HORIZONS,
) -> list[tuple[HorizonResult, dict[str, dict[str, object]], ForecastPath]]:
    needed = required_days(horizons)
    if len(series) < needed:
        raise EvaluationError(
            f"{series.asset}: {len(series)} complete days, need {needed}"
        )
    results = []
    for horizon in horizons:
        fresh = list(models())
        paths = []
        for model in fresh:
            try:
                paths.append(walk_forward(model, series, horizon))
            except EvaluationError as error:
                logger.warning("%s %s h=%d: %s", series.asset, model.name, horizon, error)
        params = {model.name: model.params() for model in fresh}
        result = score_paths(paths)
        champion_path = next(path for path in paths if path.model == result.champion)
        results.append((result, params, champion_path))
    return results


def backtest_champion_var(
    series: DailySeries, champion_path: ForecastPath, levels: Sequence[float] = LEVELS
) -> list[VarBacktest]:
    if champion_path.horizon != VAR_HORIZON:
        raise EvaluationError("VaR backtest needs the one-day forecast path")
    return [
        backtest_var(series.returns, champion_path.origins, champion_path.forecasts, level)
        for level in levels
    ]


def model_run_records(
    series: DailySeries,
    results: Sequence[tuple[HorizonResult, dict[str, dict[str, object]], ForecastPath]],
    commit: str,
    var_backtests: Sequence[VarBacktest] = (),
    var_model: str = "",
) -> list[ModelRunRecord]:
    if var_backtests and not var_model:
        raise EvaluationError("VaR records need a model name")
    snapshot = series.snapshot_hash()
    records = []
    for backtest in var_backtests:
        records.append(
            ModelRunRecord(
                task=VAR_TASK,
                model=var_model,
                asset=series.asset,
                horizon_days=VAR_HORIZON,
                params={
                    "method": "filtered_historical_simulation",
                    "residual_filter": "ewma",
                    "adaptive_conformal_gamma": ACI_GAMMA,
                    "level": backtest.level,
                },
                data_snapshot=snapshot,
                git_commit=commit,
                metrics=backtest.metrics(),
                champion=True,
            )
        )
    for result, params, _ in results:
        for score in result.scores:
            records.append(
                ModelRunRecord(
                    task=TASK,
                    model=score.model,
                    asset=series.asset,
                    horizon_days=result.horizon,
                    params=params.get(score.model, {}),
                    data_snapshot=snapshot,
                    git_commit=commit,
                    metrics={
                        **score.metrics(),
                        "first_day": series.days[0].isoformat(),
                        "last_day": series.days[-1].isoformat(),
                    },
                    champion=score.model == result.champion,
                )
            )
    return records


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr
    )
    try:
        assets = sorted({validate_asset(asset) for asset in arguments.asset})
    except HistoryError as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    try:
        store = PostgresHistoryStore.connect(os.environ.get("ML_DATABASE_URL", ""))
    except HistoryStoreError as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    failed = 0
    commit = git_commit()
    try:
        for asset in assets:
            try:
                series = daily_series(asset, store.hourly_closes(asset))
                results = evaluate_series(series)
                one_day = next(
                    path for result, _, path in results if result.horizon == VAR_HORIZON
                )
                backtests = backtest_champion_var(series, one_day)
                store.insert_model_runs(
                    model_run_records(
                        series, results, commit, backtests, f"fhs_aci_{one_day.model}"
                    )
                )
            except (EvaluationError, HistoryStoreError, VarError) as error:
                failed += 1
                logger.error("%s: %s", asset, error)
                continue
            for backtest in backtests:
                metrics = backtest.metrics()
                logger.info(
                    "%s VaR %.0f%% violations=%s/%s kupiec_p=%s christoffersen_p=%s",
                    asset,
                    backtest.level * 100,
                    metrics["violations"],
                    metrics["observations"],
                    metrics["kupiec_p_value"],
                    metrics["christoffersen_p_value"],
                )
            for result, _, _ in results:
                for score in result.scores:
                    logger.info(
                        "%s h=%d %-13s qlike=%.4f mz_beta=%.3f dm_p=%s%s",
                        asset,
                        result.horizon,
                        score.model,
                        score.qlike,
                        score.mz_beta,
                        "-" if score.dm_p_value is None else f"{score.dm_p_value:.3f}",
                        "  <- champion" if score.model == result.champion else "",
                    )
    finally:
        store.close()
    return EXIT_ASSET_FAILED if failed else EXIT_OK


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ml-worker-evaluate",
        description="Walk-forward evaluation of volatility models and champion choice per asset.",
    )
    parser.add_argument("--asset", action="append", required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
