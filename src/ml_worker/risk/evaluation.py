from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ml_worker.risk.models import ModelError, VolatilityModel
from ml_worker.risk.series import MIN_HISTORY_DAYS, DailySeries, future_sum

TEST_DAYS = 365
HORIZONS = (1, 7)
SIGNIFICANCE = 0.05
MCS_ALPHA = 0.10
MCS_RESAMPLES = 2000
MCS_BLOCK_LENGTH = 7.0
MCS_SEED = 20261220
STANDARD_ERROR_FLOOR = 1e-15
DM_MIN_OBSERVATIONS = 20
MAX_FAILED_FORECAST_SHARE = 0.05
MIN_TRAIN_DAYS = MIN_HISTORY_DAYS - TEST_DAYS


def required_days(horizons: Sequence[int], test_days: int = TEST_DAYS) -> int:
    return MIN_TRAIN_DAYS + test_days + max(horizons) - 1


class EvaluationError(RuntimeError):
    pass


@dataclass(frozen=True)
class ForecastPath:
    model: str
    complexity: int
    horizon: int
    origins: np.ndarray
    forecasts: np.ndarray
    realized: np.ndarray
    failed: int


@dataclass(frozen=True)
class ModelScore:
    model: str
    complexity: int
    horizon: int
    days: int
    qlike: float
    mse: float
    mz_alpha: float
    mz_beta: float
    mz_r2: float
    failed: int
    dm_statistic: float | None = None
    dm_p_value: float | None = None
    compared_with: str | None = None
    mcs_p_value: float | None = None
    in_mcs_90: bool | None = None
    var_guard_rejected: bool | None = None

    def metrics(self) -> dict[str, object]:
        values: dict[str, object] = {
            "test_days": self.days,
            "qlike": _finite(self.qlike),
            "mse": _finite(self.mse),
            "mz_alpha": _finite(self.mz_alpha),
            "mz_beta": _finite(self.mz_beta),
            "mz_r2": _finite(self.mz_r2),
            "failed_forecasts": self.failed,
            "dm_statistic": _finite(self.dm_statistic),
            "dm_p_value": _finite(self.dm_p_value),
            "dm_compared_with": self.compared_with,
        }
        if self.mcs_p_value is not None:
            values["mcs_p_value"] = _finite(self.mcs_p_value)
        if self.in_mcs_90 is not None:
            values["in_mcs_90"] = self.in_mcs_90
        if self.var_guard_rejected is not None:
            values["var_guard_rejected"] = self.var_guard_rejected
        return values


def _finite(value: float | None) -> float | None:
    return value if value is not None and np.isfinite(value) else None


@dataclass(frozen=True)
class HorizonResult:
    horizon: int
    scores: tuple[ModelScore, ...]
    champion: str


def qlike_losses(realized: np.ndarray, forecasts: np.ndarray) -> np.ndarray:
    ratio = realized / forecasts
    return ratio - np.log(ratio) - 1.0


def mincer_zarnowitz(
    realized: np.ndarray, forecasts: np.ndarray
) -> tuple[float, float, float]:
    design = np.column_stack([np.ones(len(forecasts)), forecasts])
    coefficients, *_ = np.linalg.lstsq(design, realized, rcond=None)
    fitted = design @ coefficients
    total = float(np.sum((realized - realized.mean()) ** 2))
    r2 = 1.0 - float(np.sum((realized - fitted) ** 2)) / total if total > 0 else 0.0
    return float(coefficients[0]), float(coefficients[1]), r2


def diebold_mariano(
    candidate_losses: np.ndarray, baseline_losses: np.ndarray, horizon: int
) -> tuple[float, float]:
    if horizon < 1 or len(candidate_losses) != len(baseline_losses):
        return 0.0, 1.0
    differential = candidate_losses - baseline_losses
    count = len(differential)
    if count <= max(horizon, 1) or not np.isfinite(differential).all():
        return 0.0, 1.0
    mean = float(differential.mean())
    centered = differential - mean
    variance = float(centered @ centered) / count
    for lag in range(1, horizon):
        weight = 1.0 - lag / horizon
        variance += 2.0 * weight * float(centered[lag:] @ centered[:-lag]) / count
    if variance <= 0:
        return 0.0, 1.0
    statistic = mean / np.sqrt(variance / count)
    correction = np.sqrt(
        (count + 1 - 2 * horizon + horizon * (horizon - 1) / count) / count
    )
    statistic *= correction
    p_value = 2.0 * float(stats.t.sf(abs(statistic), df=count - 1))
    return float(statistic), p_value


def walk_forward(
    model: VolatilityModel,
    series: DailySeries,
    horizon: int,
    test_days: int = TEST_DAYS,
) -> ForecastPath:
    total = len(series)
    first_origin = total - test_days - horizon + 1
    if first_origin < MIN_TRAIN_DAYS:
        raise EvaluationError(f"{series.asset}: not enough history for walk-forward")
    origins: list[int] = []
    forecasts: list[float] = []
    realized: list[float] = []
    failed = 0
    for origin in range(first_origin, total - horizon + 1):
        history = series.head(origin)
        try:
            forecast = model.forecast(history, horizon)
        except ModelError:
            failed += 1
            continue
        if not np.isfinite(forecast) or forecast <= 0:
            failed += 1
            continue
        origins.append(origin)
        forecasts.append(forecast)
        realized.append(future_sum(series.realized_variance, origin, horizon))
    return ForecastPath(
        model.name,
        model.complexity,
        horizon,
        np.array(origins),
        np.array(forecasts),
        np.array(realized),
        failed,
    )


def _common_losses(
    path: ForecastPath, other: ForecastPath
) -> tuple[np.ndarray, np.ndarray]:
    common, path_index, other_index = np.intersect1d(
        path.origins, other.origins, assume_unique=True, return_indices=True
    )
    if len(common) == 0:
        return np.array([]), np.array([])
    return (
        qlike_losses(path.realized[path_index], path.forecasts[path_index]),
        qlike_losses(other.realized[other_index], other.forecasts[other_index]),
    )


def score_paths(paths: Sequence[ForecastPath]) -> HorizonResult:
    usable = [
        path
        for path in paths
        if len(path.forecasts) > 0
        and path.failed
        <= MAX_FAILED_FORECAST_SHARE * (len(path.forecasts) + path.failed)
    ]
    if not usable:
        raise EvaluationError("no model produced a usable forecast path")
    usable.sort(key=lambda path: path.complexity)
    horizon = usable[0].horizon
    scores: list[ModelScore] = []
    champion = usable[0]
    for path in usable:
        losses = qlike_losses(path.realized, path.forecasts)
        alpha, beta, r2 = mincer_zarnowitz(path.realized, path.forecasts)
        statistic: float | None = None
        p_value: float | None = None
        compared: str | None = None
        if path is not champion:
            own_losses, champion_losses = _common_losses(path, champion)
            if len(own_losses) > horizon:
                statistic, p_value = diebold_mariano(
                    own_losses, champion_losses, horizon
                )
                compared = champion.model
                if (
                    own_losses.mean() < champion_losses.mean()
                    and p_value < SIGNIFICANCE
                ):
                    champion = path
        scores.append(
            ModelScore(
                model=path.model,
                complexity=path.complexity,
                horizon=horizon,
                days=len(path.forecasts),
                qlike=float(losses.mean()),
                mse=float(np.mean((path.realized - path.forecasts) ** 2)),
                mz_alpha=alpha,
                mz_beta=beta,
                mz_r2=r2,
                failed=path.failed,
                dm_statistic=statistic,
                dm_p_value=p_value,
                compared_with=compared,
            )
        )
    return HorizonResult(horizon, tuple(scores), champion.model)


@dataclass(frozen=True)
class ConfidenceSet:
    models: tuple[str, ...]
    p_values: tuple[float, ...]
    included: tuple[bool, ...]

    def p_value(self, model: str) -> float | None:
        return self.p_values[self.models.index(model)] if model in self.models else None

    def contains(self, model: str) -> bool:
        return model in self.models and self.included[self.models.index(model)]


def stationary_bootstrap_indices(
    length: int,
    resamples: int = MCS_RESAMPLES,
    block_length: float = MCS_BLOCK_LENGTH,
    seed: int = MCS_SEED,
) -> np.ndarray:
    generator = np.random.default_rng(seed)
    indices = np.empty((resamples, length), dtype=np.int64)
    indices[:, 0] = generator.integers(0, length, resamples)
    switch = 1.0 / block_length
    for position in range(1, length):
        restart = generator.random(resamples) < switch
        fresh = generator.integers(0, length, resamples)
        indices[:, position] = np.where(
            restart, fresh, (indices[:, position - 1] + 1) % length
        )
    return indices


def model_confidence_set(
    loss_matrix: np.ndarray,
    names: Sequence[str],
    alpha: float = MCS_ALPHA,
    resamples: int = MCS_RESAMPLES,
    block_length: float = MCS_BLOCK_LENGTH,
    seed: int = MCS_SEED,
) -> ConfidenceSet:
    losses = np.asarray(loss_matrix, dtype=float)
    if losses.ndim != 2 or losses.shape[1] != len(names):
        raise EvaluationError("loss matrix columns must match model names")
    if not np.isfinite(losses).all():
        raise EvaluationError("loss matrix must be finite")
    observations, total = losses.shape
    p_values = np.ones(total)
    if total > 1 and observations >= 2:
        indices = stationary_bootstrap_indices(
            observations, resamples, block_length, seed
        )
        sample_means = losses.mean(axis=0)
        boot_means = losses[indices].mean(axis=1)
        active = list(range(total))
        running = 0.0
        while len(active) >= 2:
            subset = np.array(active)
            relative = sample_means[subset] - sample_means[subset].mean()
            boot = boot_means[:, subset]
            deviations = boot - boot.mean(axis=1, keepdims=True) - relative
            errors = np.sqrt(np.mean(deviations**2, axis=0))
            safe = errors > STANDARD_ERROR_FLOOR
            divisor = np.where(safe, errors, 1.0)
            t_values = np.where(safe, relative / divisor, 0.0)
            boot_t = np.where(safe, deviations / divisor, 0.0)
            statistic = float(t_values.max())
            p_step = float(np.mean(boot_t.max(axis=1) >= statistic))
            worst = int(subset[int(np.argmax(t_values))])
            running = max(running, p_step)
            p_values[worst] = running
            active.remove(worst)
        p_values[active[0]] = 1.0
    return ConfidenceSet(
        tuple(names),
        tuple(float(value) for value in p_values),
        tuple(bool(value >= alpha) for value in p_values),
    )


def dm_hln_worse_p_value(
    comparator_losses: np.ndarray, candidate_losses: np.ndarray, horizon: int, lag: int
) -> float:
    differential = np.asarray(comparator_losses, dtype=float) - np.asarray(
        candidate_losses, dtype=float
    )
    differential = differential[np.isfinite(differential)]
    count = len(differential)
    if count <= max(lag + 1, DM_MIN_OBSERVATIONS):
        return 1.0
    mean = float(differential.mean())
    centered = differential - mean
    variance = float(centered @ centered) / count
    for step in range(1, lag + 1):
        weight = 1.0 - step / (lag + 1)
        variance += 2.0 * weight * float(centered[step:] @ centered[:-step]) / count
    if not np.isfinite(variance) or variance <= 0:
        return 1.0
    correction = np.sqrt(
        (count + 1 - 2 * horizon + horizon * (horizon - 1) / count) / count
    )
    statistic = float(correction * mean / np.sqrt(variance / count))
    if not np.isfinite(statistic):
        return 1.0
    return float(stats.t.cdf(statistic, df=count - 1))
