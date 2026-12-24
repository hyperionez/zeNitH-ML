import argparse
import logging
import os
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from ml_worker.risk.evaluation import (
    HORIZONS,
    MAX_FAILED_FORECAST_SHARE,
    SIGNIFICANCE,
    EvaluationError,
    ForecastPath,
    HorizonResult,
    ModelScore,
    diebold_mariano,
    dm_hln_worse_p_value,
    mincer_zarnowitz,
    model_confidence_set,
    qlike_losses,
    required_days,
    score_paths,
    walk_forward,
)
from ml_worker.risk.foundation import (
    CHRONOS3_TINY_MODEL,
    CHRONOS3_TINY_REVISION,
    ChronosForecastPath,
    ChronosLoader,
    ChronosSweep,
    FoundationSettings,
    chronos3_walk_forward,
    chronos_eligible,
    chronos_loader_from_settings,
    chronos_params,
    validate_revision,
)
from ml_worker.risk.history import HistoryError, validate_asset
from ml_worker.risk.models import ModelError, VolatilityModel, candidate_models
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
FZ0_DM_LAG = 5
CHRONOS_ERRORS = (ModelError, RuntimeError, OSError, ValueError)
CLASSICAL_MODELS = ("ewma", "garch11_t", "har_rv", "lightgbm_har")

logger = logging.getLogger("ml_worker.risk")


def git_commit(environment: dict[str, str] | None = None) -> str:
    source = os.environ if environment is None else environment
    value = source.get("ML_GIT_COMMIT", "").strip()
    return value if GIT_COMMIT_PATTERN.fullmatch(value) else DEFAULT_GIT_COMMIT


def evaluate_series(
    series: DailySeries,
    models: Callable[[], Sequence[VolatilityModel]] = candidate_models,
    horizons: Sequence[int] = HORIZONS,
    chronos_loader: ChronosLoader | None = None,
    chronos_revision: str = CHRONOS3_TINY_REVISION,
) -> list[tuple[HorizonResult, dict[str, dict[str, object]], ForecastPath]]:
    needed = required_days(horizons)
    if len(series) < needed:
        raise EvaluationError(
            f"{series.asset}: {len(series)} complete days, need {needed}"
        )
    if chronos_loader is not None:
        validate_revision(chronos_revision)
    sweep, chronos_state = _chronos_sweep(series, chronos_loader)
    results = []
    for horizon in horizons:
        fresh = list(models())
        paths = []
        for model in fresh:
            try:
                paths.append(walk_forward(model, series, horizon))
            except EvaluationError as error:
                logger.warning(
                    "%s %s h=%d: %s", series.asset, model.name, horizon, error
                )
        params = {model.name: model.params() for model in fresh}
        result = score_paths(paths)
        champion_path = next(path for path in paths if path.model == result.champion)
        if chronos_state is not None:
            params = {
                name: {**values, **chronos_state, "chronos_revision": chronos_revision}
                for name, values in params.items()
            }
        chronos_path = None if sweep is None else sweep.paths.get(horizon)
        if sweep is not None and chronos_path is not None:
            fallback = (
                result.champion if result.champion in CLASSICAL_MODELS else "ewma"
            )
            result, champion_path = _promote(
                series, result, champion_path, paths, chronos_path
            )
            params[CHRONOS3_TINY_MODEL] = chronos_params(
                chronos_revision, sweep.smearing_factors, fallback
            )
        results.append((result, params, champion_path))
    return results


def _chronos_sweep(
    series: DailySeries, loader: ChronosLoader | None
) -> tuple[ChronosSweep | None, dict[str, object] | None]:
    if loader is None:
        return None, None
    if not chronos_eligible(series):
        logger.info(
            "%s: %s skipped, test window overlaps its training cutoff",
            series.asset,
            CHRONOS3_TINY_MODEL,
        )
        return None, {"chronos_evaluated": False}
    try:
        return chronos3_walk_forward(series, loader()), {"chronos_evaluated": True}
    except CHRONOS_ERRORS as error:
        logger.warning(
            "%s: %s not evaluated (%s)",
            series.asset,
            CHRONOS3_TINY_MODEL,
            type(error).__name__,
        )
        return None, {"chronos_evaluated": False, "chronos_load_failed": True}


def _common(
    left: ForecastPath, right: ForecastPath
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    common, left_index, right_index = np.intersect1d(
        left.origins, right.origins, assume_unique=True, return_indices=True
    )
    return common, left_index, right_index


def _usable(path: ForecastPath) -> bool:
    total = len(path.forecasts) + path.failed
    return len(path.forecasts) > 0 and path.failed <= MAX_FAILED_FORECAST_SHARE * total


def _var_guard(
    series: DailySeries, candidate: ForecastPath, incumbent: ForecastPath
) -> bool:
    from ml_worker.risk.covariance_eval import fz0_losses

    try:
        candidate_tests = backtest_champion_var(series, candidate)
        incumbent_tests = backtest_champion_var(series, incumbent)
    except (VarError, EvaluationError):
        return True
    for own, other in zip(candidate_tests, incumbent_tests, strict=True):
        own_pass = (
            own.coverage.kupiec_p_value >= SIGNIFICANCE
            and own.coverage.independence_p_value >= SIGNIFICANCE
        )
        other_pass = (
            other.coverage.kupiec_p_value >= SIGNIFICANCE
            and other.coverage.independence_p_value >= SIGNIFICANCE
        )
        if other_pass and not own_pass:
            return True
        alpha = 1.0 - own.level
        own_losses = _fz0_by_origin(series, candidate.origins, own, alpha, fz0_losses)
        other_losses = _fz0_by_origin(
            series, incumbent.origins, other, alpha, fz0_losses
        )
        common = sorted(set(own_losses) & set(other_losses))
        if common:
            worse = dm_hln_worse_p_value(
                np.array([other_losses[origin] for origin in common]),
                np.array([own_losses[origin] for origin in common]),
                VAR_HORIZON,
                FZ0_DM_LAG,
            )
            if worse < SIGNIFICANCE:
                return True
    return False


def _fz0_by_origin(
    series: DailySeries,
    origins: np.ndarray,
    backtest: VarBacktest,
    alpha: float,
    fz0_losses: Callable,
) -> dict[int, float]:
    values = np.array([estimate.value_at_risk for estimate in backtest.estimates])
    shortfalls = np.array(
        [estimate.expected_shortfall for estimate in backtest.estimates]
    )
    losses = fz0_losses(
        series.returns[np.asarray(origins, dtype=int)], values, shortfalls, alpha
    )
    return {
        int(origin): float(loss)
        for origin, loss in zip(origins, losses, strict=True)
        if np.isfinite(loss)
    }


def _promote(
    series: DailySeries,
    result: HorizonResult,
    champion_path: ForecastPath,
    paths: Sequence[ForecastPath],
    chronos_path: ChronosForecastPath,
) -> tuple[HorizonResult, ForecastPath]:
    horizon = result.horizon
    candidates = [path for path in paths if _usable(path)] + (
        [chronos_path] if _usable(chronos_path) else []
    )
    mcs = None
    if len(candidates) >= 2:
        shared = candidates[0].origins
        for path in candidates[1:]:
            shared = np.intersect1d(shared, path.origins, assume_unique=True)
        if len(shared) >= 2:
            columns = []
            for path in candidates:
                index = np.searchsorted(path.origins, shared)
                columns.append(
                    qlike_losses(path.realized[index], path.forecasts[index])
                )
            try:
                mcs = model_confidence_set(
                    np.column_stack(columns), [path.model for path in candidates]
                )
            except EvaluationError as error:
                logger.warning(
                    "%s h=%d: MCS skipped (%s)", series.asset, horizon, error
                )
    statistic = p_value = None
    better = False
    if _usable(chronos_path):
        common, own_index, champion_index = _common(chronos_path, champion_path)
        if len(common) > horizon:
            own_losses = qlike_losses(
                chronos_path.realized[own_index], chronos_path.forecasts[own_index]
            )
            champion_losses = qlike_losses(
                champion_path.realized[champion_index],
                champion_path.forecasts[champion_index],
            )
            statistic, p_value = diebold_mariano(own_losses, champion_losses, horizon)
            better = bool(
                own_losses.mean() < champion_losses.mean() and p_value < SIGNIFICANCE
            )
    in_mcs = bool(mcs is not None and mcs.contains(CHRONOS3_TINY_MODEL))
    guard_rejected = None
    if horizon == VAR_HORIZON and better and in_mcs:
        guard_rejected = _var_guard(series, chronos_path, champion_path)
    elif horizon == VAR_HORIZON:
        guard_rejected = False
    promoted = better and in_mcs and not guard_rejected
    scores = [
        replace(
            score,
            mcs_p_value=mcs.p_value(score.model),
            in_mcs_90=mcs.contains(score.model),
        )
        if mcs is not None and score.model in mcs.models
        else score
        for score in result.scores
    ]
    scores.append(
        _chronos_score(
            chronos_path, statistic, p_value, champion_path.model, mcs, guard_rejected
        )
    )
    champion = CHRONOS3_TINY_MODEL if promoted else result.champion
    chosen = chronos_path if promoted else champion_path
    return HorizonResult(horizon, tuple(scores), champion), chosen


def _chronos_score(
    path: ChronosForecastPath,
    statistic: float | None,
    p_value: float | None,
    compared_with: str,
    mcs: object,
    guard_rejected: bool | None,
) -> ModelScore:
    has_values = len(path.forecasts) > 0
    alpha, beta, r2 = (
        mincer_zarnowitz(path.realized, path.forecasts)
        if len(path.forecasts) > 1
        else (
            float("nan"),
            float("nan"),
            float("nan"),
        )
    )
    return ModelScore(
        model=path.model,
        complexity=path.complexity,
        horizon=path.horizon,
        days=len(path.forecasts),
        qlike=float(qlike_losses(path.realized, path.forecasts).mean())
        if has_values
        else float("nan"),
        mse=float(np.mean((path.realized - path.forecasts) ** 2))
        if has_values
        else float("nan"),
        mz_alpha=alpha,
        mz_beta=beta,
        mz_r2=r2,
        failed=path.failed,
        dm_statistic=statistic,
        dm_p_value=p_value,
        compared_with=compared_with if p_value is not None else None,
        mcs_p_value=None if mcs is None else mcs.p_value(path.model),
        in_mcs_90=bool(mcs is not None and mcs.contains(path.model)),
        var_guard_rejected=guard_rejected,
    )


def backtest_champion_var(
    series: DailySeries, champion_path: ForecastPath, levels: Sequence[float] = LEVELS
) -> list[VarBacktest]:
    if champion_path.horizon != VAR_HORIZON:
        raise EvaluationError("VaR backtest needs the one-day forecast path")
    return [
        backtest_var(
            series.returns, champion_path.origins, champion_path.forecasts, level
        )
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
        settings = FoundationSettings.from_environment()
    except ModelError as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    try:
        store = PostgresHistoryStore.connect(os.environ.get("ML_DATABASE_URL", ""))
    except HistoryStoreError as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    failed = 0
    commit = git_commit()
    loader = None if arguments.no_chronos else chronos_loader_from_settings(settings)
    try:
        for asset in assets:
            try:
                series = daily_series(asset, store.hourly_closes(asset))
                results = evaluate_series(
                    series, chronos_loader=loader, chronos_revision=settings.revision
                )
                one_day = next(
                    path for result, _, path in results if result.horizon == VAR_HORIZON
                )
                backtests = backtest_champion_var(series, one_day)
                store.insert_model_runs(
                    model_run_records(
                        series, results, commit, backtests, f"fhs_aci_{one_day.model}"
                    )
                )
            except (EvaluationError, HistoryStoreError, ModelError, VarError) as error:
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
        if loader is not None:
            loader.close()
        store.close()
    return EXIT_ASSET_FAILED if failed else EXIT_OK


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ml-worker-evaluate",
        description="Walk-forward evaluation of volatility models and champion choice per asset.",
    )
    parser.add_argument("--asset", action="append", required=True)
    parser.add_argument(
        "--no-chronos",
        action="store_true",
        help=f"evaluate only the classical models, without {CHRONOS3_TINY_MODEL}",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
