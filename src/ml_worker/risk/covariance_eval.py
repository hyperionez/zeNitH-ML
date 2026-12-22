import argparse
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np
from scipy import linalg, stats

from ml_worker.risk.covariance import (
    COVARIANCE_TASK,
    FHS_CHOLESKY,
    FHS_DIRECT,
    MARKET_ASSET,
    METHOD_DCC,
    METHOD_LW_CC,
    METHOD_SAMPLE,
    METHODS,
    AlignedReturns,
    CovarianceError,
    align_core,
    dcc_correlation_path,
    fit_dcc_garch,
    ledoit_wolf_constant_corr,
    sample_correlation,
    standardize_returns,
)
from ml_worker.risk.evaluate import git_commit
from ml_worker.risk.history import HistoryError, validate_asset
from ml_worker.risk.models import EWMA_WARMUP_DAYS
from ml_worker.risk.series import (
    DailySeries,
    HourlyClose,
    daily_series,
    hourly_log_returns,
)
from ml_worker.risk.store import HistoryStoreError, ModelRunRecord, PostgresHistoryStore
from ml_worker.risk.var import MIN_RESIDUALS, coverage_test

TEST_DAYS = 365
REFIT_EVERY_DAYS = 20
RESIDUAL_WINDOW = 500
LEVELS = (0.95, 0.99)
PRIMARY_LEVEL = 0.95
INV_VOL_WINDOW = 60
INV_VOL_REFRESH_DAYS = 30
DM_MAX_LAG = 5
SIGNIFICANCE = 0.05
MAX_FAILURE_SHARE = 0.05
CHOLESKY_JITTER = 1e-6
REALIZED_FLOOR = 1e-12
PROFILE_EQUAL = "EW"
PROFILE_INVERSE_VOL = "INV_VOL"
PROFILE_BTC_CORE = "BTC_CORE"
BTC = "BTC"
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ABORTED = 2

logger = logging.getLogger("ml_worker.risk")


@dataclass
class ProfileScores:
    qlike: list[float] = field(default_factory=list)
    fz0: dict[float, list[float]] = field(default_factory=lambda: {level: [] for level in LEVELS})
    violations: dict[float, list[bool]] = field(
        default_factory=lambda: {level: [] for level in LEVELS}
    )


@dataclass
class ModelScores:
    method: str
    attempts: int = 0
    failures: int = 0
    profiles: dict[str, ProfileScores] = field(default_factory=dict)
    cholesky_fz0: dict[str, list[float]] = field(default_factory=dict)
    cholesky_violations: dict[str, list[bool]] = field(default_factory=dict)

    def failure_share(self) -> float:
        return self.failures / self.attempts if self.attempts else 1.0


@dataclass(frozen=True)
class CovarianceEvalResult:
    champion: str
    fhs_mode: str
    core_assets: tuple[str, ...]
    test_days: int
    dcc_parameters: tuple[float, float] | None
    lw_shrinkage_delta: float
    model_metrics: dict[str, dict[str, object]]
    data_snapshot: bytes


def fz0_losses(returns: np.ndarray, var: np.ndarray, es: np.ndarray, alpha: float) -> np.ndarray:
    returns = np.asarray(returns, dtype=float)
    value = -np.asarray(var, dtype=float)
    shortfall = -np.asarray(es, dtype=float)
    valid = (
        np.isfinite(value)
        & np.isfinite(shortfall)
        & np.isfinite(returns)
        & (value < 0)
        & (shortfall <= value)
    )
    losses = np.full(len(returns), np.nan)
    hit = returns <= value
    losses[valid] = (
        -(1.0 / (alpha * shortfall[valid])) * hit[valid] * (value[valid] - returns[valid])
        + value[valid] / shortfall[valid]
        + np.log(-shortfall[valid])
        - 1.0
    )
    return losses


def diebold_mariano_nw(
    candidate: np.ndarray, baseline: np.ndarray, max_lag: int = DM_MAX_LAG
) -> tuple[float, float]:
    differential = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    differential = differential[np.isfinite(differential)]
    count = len(differential)
    if count <= max_lag + 1:
        return 0.0, 1.0
    mean = float(differential.mean())
    centered = differential - mean
    variance = float(centered @ centered) / count
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1)
        variance += 2.0 * weight * float(centered[lag:] @ centered[:-lag]) / count
    if not np.isfinite(variance) or variance <= 0:
        return 0.0, 1.0
    statistic = mean / np.sqrt(variance / count)
    return float(statistic), float(stats.norm.cdf(statistic))


def _cholesky(matrix: np.ndarray) -> np.ndarray | None:
    for jitter in (0.0, CHOLESKY_JITTER):
        try:
            return np.linalg.cholesky(matrix + jitter * np.eye(len(matrix)))
        except np.linalg.LinAlgError:
            continue
    return None


def recolor(residuals: np.ndarray, correlation: np.ndarray) -> np.ndarray | None:
    historical = np.corrcoef(residuals.T)
    historical_lower = _cholesky(historical)
    forecast_lower = _cholesky(correlation)
    if historical_lower is None or forecast_lower is None:
        return None
    whitened = linalg.solve_triangular(historical_lower, residuals.T, lower=True)
    recolored = (forecast_lower @ whitened).T
    return recolored if np.isfinite(recolored).all() else None


def multivariate_fhs_var_es(
    weights: np.ndarray, variances: np.ndarray, scenarios: np.ndarray, level: float
) -> tuple[float, float]:
    losses = -(scenarios * np.sqrt(variances)) @ weights
    value_at_risk = float(np.quantile(losses, level, method="linear"))
    expected_shortfall = float(losses[losses >= value_at_risk].mean())
    return value_at_risk, expected_shortfall


def synthetic_weights(
    profile: str, assets: Sequence[str], recent_returns: np.ndarray
) -> np.ndarray | None:
    count = len(assets)
    if profile == PROFILE_EQUAL:
        return np.full(count, 1.0 / count)
    if profile == PROFILE_INVERSE_VOL:
        deviations = recent_returns.std(axis=0, ddof=1)
        if not np.isfinite(deviations).all() or (deviations <= 0).any():
            return None
        inverse = 1.0 / deviations
        return inverse / inverse.sum()
    if profile == PROFILE_BTC_CORE and BTC in assets and count > 1:
        weights = np.full(count, 0.5 / (count - 1))
        weights[list(assets).index(BTC)] = 0.5
        return weights
    return None


def _correlation_forecasts(
    method: str, aligned: AlignedReturns, residuals: np.ndarray, first_day: int
) -> tuple[dict[int, np.ndarray], tuple[float, float] | None, float]:
    days = len(aligned.days)
    forecasts: dict[int, np.ndarray] = {}
    parameters: tuple[float, float] | None = None
    delta = float("nan")
    for block_start in range(first_day, days, REFIT_EVERY_DAYS):
        block = range(block_start, min(block_start + REFIT_EVERY_DAYS, days))
        history = residuals[: block_start - EWMA_WARMUP_DAYS]
        if method == METHOD_SAMPLE:
            for day in block:
                forecasts[day] = sample_correlation(aligned.returns[:day])
            continue
        try:
            shrinkage = ledoit_wolf_constant_corr(history)
        except CovarianceError:
            continue
        delta = shrinkage.delta
        if method == METHOD_LW_CC:
            for day in block:
                forecasts[day] = shrinkage.correlation
            continue
        try:
            estimate = fit_dcc_garch(history, shrinkage.correlation)
        except CovarianceError:
            continue
        if not estimate.converged or estimate.a < 1e-4:
            continue
        parameters = (estimate.a, estimate.b)
        last = block[-1]
        path = dcc_correlation_path(
            residuals[: last - EWMA_WARMUP_DAYS], shrinkage.correlation, estimate.a, estimate.b
        )
        for day in block:
            forecasts[day] = path[day - EWMA_WARMUP_DAYS]
    return forecasts, parameters, delta


def _intraday_covariance(
    hourly: Mapping[str, Mapping[date, np.ndarray]], assets: Sequence[str], day: date
) -> np.ndarray | None:
    columns = []
    for asset in assets:
        returns = hourly.get(asset, {}).get(day)
        if returns is None or len(returns) != 24:
            return None
        columns.append(returns)
    matrix = np.column_stack(columns)
    return matrix.T @ matrix


def _score_day(
    scores: ModelScores,
    profile: str,
    weights: np.ndarray,
    variances: np.ndarray,
    correlation: np.ndarray,
    window: np.ndarray,
    realized_covariance: np.ndarray | None,
    realized_return: float,
) -> None:
    profile_scores = scores.profiles.setdefault(profile, ProfileScores())
    sigma = np.sqrt(variances)
    forecast_variance = float(weights @ (np.outer(sigma, sigma) * correlation) @ weights)
    if realized_covariance is not None and forecast_variance > 0:
        realized = max(float(weights @ realized_covariance @ weights), REALIZED_FLOOR)
        ratio = realized / forecast_variance
        profile_scores.qlike.append(ratio - np.log(ratio) - 1.0)
    else:
        profile_scores.qlike.append(np.nan)
    for level in LEVELS:
        value_at_risk, expected_shortfall = multivariate_fhs_var_es(weights, variances, window, level)
        loss = fz0_losses(
            np.array([realized_return]),
            np.array([value_at_risk]),
            np.array([expected_shortfall]),
            1.0 - level,
        )[0]
        profile_scores.fz0[level].append(float(loss))
        profile_scores.violations[level].append(bool(realized_return < -value_at_risk))


def _mean(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    return float(array.mean()) if len(array) else float("nan")


def _paired(left: Sequence[float], right: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    first = np.asarray(left, dtype=float)
    second = np.asarray(right, dtype=float)
    mask = np.isfinite(first) & np.isfinite(second)
    return first[mask], second[mask]


def _coverage_passes(violations: Sequence[bool], level: float) -> bool:
    if len(violations) < 2:
        return False
    coverage = coverage_test(list(violations), level)
    return coverage.kupiec_p_value >= SIGNIFICANCE and coverage.independence_p_value >= SIGNIFICANCE


def _beats(candidate: ModelScores, incumbent: ModelScores) -> tuple[bool, dict[str, object]]:
    profiles = sorted(set(candidate.profiles) & set(incumbent.profiles))
    wins = {"qlike": 0, "fz0_95": 0}
    worse = {"qlike": 0, "fz0_95": 0}
    detail: dict[str, object] = {"compared_with": incumbent.method}
    for profile in profiles:
        pairs = {
            "qlike": _paired(candidate.profiles[profile].qlike, incumbent.profiles[profile].qlike),
            "fz0_95": _paired(
                candidate.profiles[profile].fz0[PRIMARY_LEVEL],
                incumbent.profiles[profile].fz0[PRIMARY_LEVEL],
            ),
        }
        for metric, (own, other) in pairs.items():
            if len(own) <= DM_MAX_LAG + 1:
                continue
            _, better_p = diebold_mariano_nw(own, other)
            _, worse_p = diebold_mariano_nw(other, own)
            detail[f"{profile}_{metric}_dm_p"] = better_p
            if own.mean() < other.mean() and better_p < SIGNIFICANCE:
                wins[metric] += 1
            if own.mean() > other.mean() and worse_p < SIGNIFICANCE:
                worse[metric] += 1
    needed = 2 if len(profiles) >= 3 else max(len(profiles), 1)
    improved = [metric for metric in wins if wins[metric] >= needed]
    not_worse = all(worse[metric] == 0 for metric in wins if metric not in improved)
    coverage_kept = sum(
        _coverage_passes(candidate.profiles[profile].violations[PRIMARY_LEVEL], PRIMARY_LEVEL)
        for profile in profiles
    ) >= sum(
        _coverage_passes(incumbent.profiles[profile].violations[PRIMARY_LEVEL], PRIMARY_LEVEL)
        for profile in profiles
    )
    reliable = candidate.failure_share() <= MAX_FAILURE_SHARE
    detail.update({"wins": wins, "worse": worse, "coverage_kept": coverage_kept})
    return bool(improved and not_worse and coverage_kept and reliable), detail


def _cholesky_wins(scores: ModelScores) -> bool:
    profiles = sorted(set(scores.profiles) & set(scores.cholesky_fz0))
    if not profiles:
        return False
    better = 0
    for profile in profiles:
        direct, recolored = _paired(scores.profiles[profile].fz0[PRIMARY_LEVEL], scores.cholesky_fz0[profile])
        if len(direct) and recolored.mean() < direct.mean():
            better += 1
    needed = 2 if len(profiles) >= 3 else len(profiles)
    kept = sum(
        _coverage_passes(scores.cholesky_violations[profile], PRIMARY_LEVEL) for profile in profiles
    ) >= sum(
        _coverage_passes(scores.profiles[profile].violations[PRIMARY_LEVEL], PRIMARY_LEVEL)
        for profile in profiles
    )
    return better >= needed and kept


def _metrics(scores: ModelScores) -> dict[str, object]:
    result: dict[str, object] = {
        "attempts": scores.attempts,
        "failures": scores.failures,
        "failure_share": scores.failure_share(),
    }
    for profile, profile_scores in scores.profiles.items():
        result[f"{profile}_qlike"] = _mean(profile_scores.qlike)
        for level in LEVELS:
            tag = round(level * 100)
            result[f"{profile}_fz0_{tag}"] = _mean(profile_scores.fz0[level])
            violations = profile_scores.violations[level]
            if len(violations) >= 2:
                coverage = coverage_test(violations, level)
                result[f"{profile}_kupiec_p_{tag}"] = coverage.kupiec_p_value
                result[f"{profile}_christoffersen_p_{tag}"] = coverage.independence_p_value
                result[f"{profile}_violations_{tag}"] = coverage.violations
    for profile, losses in scores.cholesky_fz0.items():
        result[f"{profile}_cholesky_fz0_95"] = _mean(losses)
    return {key: value for key, value in result.items() if not (isinstance(value, float) and not np.isfinite(value))}


def evaluate_covariance_models(
    series_map: Mapping[str, DailySeries],
    hourly_map: Mapping[str, Sequence[HourlyClose]],
    test_days: int = TEST_DAYS,
) -> CovarianceEvalResult:
    aligned = align_core(series_map)
    days = len(aligned.days)
    first_day = days - test_days
    if first_day - EWMA_WARMUP_DAYS < MIN_RESIDUALS:
        raise CovarianceError("not enough history before the test window")
    standardized = standardize_returns(aligned.returns)
    hourly = {asset: hourly_log_returns(hourly_map.get(asset, ())) for asset in aligned.assets}
    scores = {method: ModelScores(method) for method in METHODS}
    forecasts: dict[str, dict[int, np.ndarray]] = {}
    dcc_parameters: tuple[float, float] | None = None
    lw_delta = float("nan")
    for method in METHODS:
        forecasts[method], parameters, delta = _correlation_forecasts(
            method, aligned, standardized.residuals, first_day
        )
        if method == METHOD_DCC:
            dcc_parameters = parameters
        if method == METHOD_LW_CC:
            lw_delta = delta
    inverse_weights: np.ndarray | None = None
    for day in range(first_day, days):
        offset = day - EWMA_WARMUP_DAYS
        if (day - first_day) % INV_VOL_REFRESH_DAYS == 0:
            inverse_weights = synthetic_weights(
                PROFILE_INVERSE_VOL, aligned.assets, aligned.returns[day - INV_VOL_WINDOW : day]
            )
        profiles = {
            PROFILE_EQUAL: synthetic_weights(PROFILE_EQUAL, aligned.assets, aligned.returns[:day]),
            PROFILE_INVERSE_VOL: inverse_weights,
            PROFILE_BTC_CORE: synthetic_weights(PROFILE_BTC_CORE, aligned.assets, aligned.returns[:day]),
        }
        window = standardized.residuals[max(0, offset - RESIDUAL_WINDOW) : offset]
        variances = standardized.variances[offset]
        realized_covariance = _intraday_covariance(hourly, aligned.assets, aligned.days[day])
        for method in METHODS:
            model = scores[method]
            model.attempts += 1
            correlation = forecasts[method].get(day)
            if correlation is None or len(window) < MIN_RESIDUALS:
                model.failures += 1
                continue
            recolored = recolor(window, correlation) if method == METHOD_DCC else None
            for profile, weights in profiles.items():
                if weights is None:
                    continue
                realized_return = float(aligned.returns[day] @ weights)
                _score_day(model, profile, weights, variances, correlation, window, realized_covariance, realized_return)
                if recolored is not None:
                    value_at_risk, expected_shortfall = multivariate_fhs_var_es(
                        weights, variances, recolored, PRIMARY_LEVEL
                    )
                    loss = fz0_losses(
                        np.array([realized_return]),
                        np.array([value_at_risk]),
                        np.array([expected_shortfall]),
                        1.0 - PRIMARY_LEVEL,
                    )[0]
                    model.cholesky_fz0.setdefault(profile, []).append(float(loss))
                    model.cholesky_violations.setdefault(profile, []).append(
                        bool(realized_return < -value_at_risk)
                    )
    champion = METHOD_SAMPLE
    comparisons: dict[str, dict[str, object]] = {}
    for candidate in (METHOD_LW_CC, METHOD_DCC):
        won, detail = _beats(scores[candidate], scores[champion])
        comparisons[candidate] = detail
        if won:
            champion = candidate
    fhs_mode = FHS_CHOLESKY if champion == METHOD_DCC and _cholesky_wins(scores[champion]) else FHS_DIRECT
    model_metrics = {
        method: {**_metrics(scores[method]), "comparison": comparisons.get(method, {})} for method in METHODS
    }
    return CovarianceEvalResult(
        champion=champion,
        fhs_mode=fhs_mode,
        core_assets=aligned.assets,
        test_days=test_days,
        dcc_parameters=dcc_parameters,
        lw_shrinkage_delta=lw_delta,
        model_metrics=model_metrics,
        data_snapshot=aligned.snapshot_hash(),
    )


def covariance_model_runs(result: CovarianceEvalResult, commit: str) -> list[ModelRunRecord]:
    records = []
    for method in METHODS:
        params: dict[str, object] = {
            "core_assets": list(result.core_assets),
            "test_days": result.test_days,
            "refit_every_days": REFIT_EVERY_DAYS,
            "residual_window": RESIDUAL_WINDOW,
            "fhs_mode": result.fhs_mode if method == result.champion else FHS_DIRECT,
        }
        if method == METHOD_DCC and result.dcc_parameters is not None:
            params["dcc_a"], params["dcc_b"] = result.dcc_parameters
        if method != METHOD_SAMPLE and np.isfinite(result.lw_shrinkage_delta):
            params["lw_shrinkage_delta"] = result.lw_shrinkage_delta
        records.append(
            ModelRunRecord(
                task=COVARIANCE_TASK,
                model=method,
                asset=MARKET_ASSET,
                horizon_days=1,
                params=params,
                data_snapshot=result.data_snapshot,
                git_commit=commit,
                metrics=_json_ready(result.model_metrics[method]),
                champion=method == result.champion,
            )
        )
    return records


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, bool | int | str) or value is None:
        return value
    if isinstance(value, float | np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return str(value)


def load_market_series(
    store: PostgresHistoryStore, assets: Sequence[str]
) -> tuple[dict[str, DailySeries], dict[str, list[HourlyClose]]]:
    series_map: dict[str, DailySeries] = {}
    hourly_map: dict[str, list[HourlyClose]] = {}
    for asset in assets:
        bars = store.hourly_closes(asset)
        if not bars:
            continue
        hourly_map[asset] = bars
        series_map[asset] = daily_series(asset, bars)
    return series_map, hourly_map


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    try:
        store = PostgresHistoryStore.connect(os.environ.get("ML_DATABASE_URL", ""))
    except HistoryStoreError as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    try:
        assets = arguments.asset or store.forecast_assets()
        valid = sorted({validate_asset(asset) for asset in assets})
        series_map, hourly_map = load_market_series(store, valid)
        result = evaluate_covariance_models(series_map, hourly_map)
        if arguments.save:
            store.insert_model_runs(covariance_model_runs(result, git_commit()))
    except (CovarianceError, HistoryError, HistoryStoreError) as error:
        logger.error("%s", error)
        return EXIT_FAILED
    finally:
        store.close()
    logger.info(
        "covariance champion=%s fhs_mode=%s core=%s dcc=%s",
        result.champion,
        result.fhs_mode,
        ",".join(result.core_assets),
        result.dcc_parameters,
    )
    for method, metrics in result.model_metrics.items():
        logger.info("%s %s", method, {key: value for key, value in metrics.items() if key != "comparison"})
    return EXIT_OK


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ml-worker-covariance",
        description="Walk-forward comparison of sample, Ledoit-Wolf and DCC-GARCH correlations.",
    )
    parser.add_argument("--asset", action="append")
    parser.add_argument("--save", action="store_true", help="store the result in model_runs")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
