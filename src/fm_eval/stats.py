from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ml_worker.risk.covariance_eval import fz0_losses
from ml_worker.risk.evaluation import qlike_losses
from ml_worker.risk.var import coverage_test

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_BLOCK_LENGTH = 7.0
BOOTSTRAP_SEED = 20261220
MCS_ALPHA = 0.10
DM_MIN_OBSERVATIONS = 20
FZ0_DM_LAG = 5
STANDARD_ERROR_FLOOR = 1e-15
SIGNIFICANCE = 0.05
EXACT_FIT_TOLERANCE = 1e-12


@dataclass(frozen=True)
class MzHacResult:
    alpha: float
    beta: float
    observations: int
    lag: int
    wald_stat: float | None
    wald_p: float | None


@dataclass(frozen=True)
class DmHlnResult:
    statistic: float
    p_better: float
    p_worse: float
    observations: int
    lag: int


@dataclass(frozen=True)
class McsResult:
    models: tuple[str, ...]
    p_values: tuple[float, ...]
    ranks: tuple[int, ...]
    included: tuple[bool, ...]
    observations: int


@dataclass(frozen=True)
class PanelBootstrapResult:
    mean_difference: float
    p_better: float
    p_worse: float
    ci_low: float
    ci_high: float
    days: int


@dataclass(frozen=True)
class VarScore:
    observations: int
    violations: int
    violation_rate: float
    kupiec_p: float
    christoffersen_p: float
    conditional_p: float
    passes: bool
    fz0_mean: float | None
    invariant_violations: int


def mincer_zarnowitz_hac(
    realized: np.ndarray, forecasts: np.ndarray, lag: int
) -> MzHacResult:
    target = np.asarray(realized, dtype=float)
    regressor = np.asarray(forecasts, dtype=float)
    count = len(target)
    design = np.column_stack([np.ones(count), regressor])
    coefficients = np.array([np.nan, np.nan])
    if count >= 2 and np.isfinite(design).all() and np.isfinite(target).all():
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    alpha, beta = float(coefficients[0]), float(coefficients[1])
    if count <= lag + 3 or not np.isfinite(coefficients).all():
        return MzHacResult(alpha, beta, count, lag, None, None)
    residuals = target - design @ coefficients
    scale = max(float(np.max(np.abs(target))), EXACT_FIT_TOLERANCE)
    if float(np.max(np.abs(residuals))) <= EXACT_FIT_TOLERANCE * scale:
        if np.allclose(coefficients, [0.0, 1.0], atol=EXACT_FIT_TOLERANCE * 1e3):
            return MzHacResult(alpha, beta, count, lag, 0.0, 1.0)
        return MzHacResult(alpha, beta, count, lag, None, None)
    scores = design * residuals[:, None]
    omega = scores.T @ scores / count
    for step in range(1, lag + 1):
        cross = scores[step:].T @ scores[:-step] / count
        omega += (1.0 - step / (lag + 1)) * (cross + cross.T)
    try:
        inverse = np.linalg.inv(design.T @ design)
        covariance = count / (count - 2) * count * inverse @ omega @ inverse
        difference = coefficients - np.array([0.0, 1.0])
        wald = float(difference @ np.linalg.inv(covariance) @ difference)
    except np.linalg.LinAlgError:
        return MzHacResult(alpha, beta, count, lag, None, None)
    if not np.isfinite(wald) or wald < 0:
        return MzHacResult(alpha, beta, count, lag, None, None)
    return MzHacResult(alpha, beta, count, lag, wald, float(stats.chi2.sf(wald, df=2)))


def dm_hln_one_sided(
    comparator_losses: np.ndarray,
    candidate_losses: np.ndarray,
    horizon: int,
    lag: int | None = None,
) -> DmHlnResult:
    used_lag = horizon - 1 if lag is None else lag
    differential = np.asarray(comparator_losses, dtype=float) - np.asarray(
        candidate_losses, dtype=float
    )
    differential = differential[np.isfinite(differential)]
    count = len(differential)
    if count <= max(used_lag + 1, DM_MIN_OBSERVATIONS):
        return DmHlnResult(0.0, 1.0, 1.0, count, used_lag)
    mean = float(differential.mean())
    centered = differential - mean
    variance = float(centered @ centered) / count
    for step in range(1, used_lag + 1):
        weight = 1.0 - step / (used_lag + 1)
        variance += 2.0 * weight * float(centered[step:] @ centered[:-step]) / count
    if not np.isfinite(variance) or variance <= 0:
        return DmHlnResult(0.0, 1.0, 1.0, count, used_lag)
    correction = np.sqrt(
        (count + 1 - 2 * horizon + horizon * (horizon - 1) / count) / count
    )
    statistic = float(correction * mean / np.sqrt(variance / count))
    if not np.isfinite(statistic):
        return DmHlnResult(0.0, 1.0, 1.0, count, used_lag)
    return DmHlnResult(
        statistic,
        float(stats.t.sf(statistic, df=count - 1)),
        float(stats.t.cdf(statistic, df=count - 1)),
        count,
        used_lag,
    )


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    values = np.array(
        [1.0 if not np.isfinite(value) else float(value) for value in p_values]
    )
    total = len(values)
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(total)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, (total - position) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    values = np.array(
        [1.0 if not np.isfinite(value) else float(value) for value in p_values]
    )
    total = len(values)
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(total)
    running = 1.0
    for position in range(total - 1, -1, -1):
        index = order[position]
        running = min(running, total / (position + 1) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def stationary_bootstrap_indices(
    length: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
    block_length: float = BOOTSTRAP_BLOCK_LENGTH,
    seed: int = BOOTSTRAP_SEED,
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
    resamples: int = BOOTSTRAP_RESAMPLES,
    block_length: float = BOOTSTRAP_BLOCK_LENGTH,
    seed: int = BOOTSTRAP_SEED,
) -> McsResult:
    losses = np.asarray(loss_matrix, dtype=float)
    observations, total = losses.shape
    if total != len(names):
        raise ValueError("loss matrix columns must match names")
    if not np.isfinite(losses).all():
        raise ValueError("loss matrix must be finite")
    p_values = np.ones(total)
    ranks = np.ones(total, dtype=int)
    if total <= 1 or observations < 2:
        return McsResult(
            tuple(names), tuple(p_values), tuple(ranks), (True,) * total, observations
        )
    indices = stationary_bootstrap_indices(observations, resamples, block_length, seed)
    sample_means = losses.mean(axis=0)
    boot_means = losses[indices].mean(axis=1)
    active = list(range(total))
    running = 0.0
    next_rank = total
    while len(active) >= 2:
        subset = np.array(active)
        means = sample_means[subset]
        boot = boot_means[:, subset]
        relative = means - means.mean()
        boot_relative = boot - boot.mean(axis=1, keepdims=True)
        deviations = boot_relative - relative
        errors = np.sqrt(np.mean(deviations**2, axis=0))
        safe = errors > STANDARD_ERROR_FLOOR
        t_values = np.where(safe, relative / np.where(safe, errors, 1.0), 0.0)
        boot_t = np.where(safe, deviations / np.where(safe, errors, 1.0), 0.0)
        statistic = float(t_values.max())
        p_step = float(np.mean(boot_t.max(axis=1) >= statistic))
        worst = int(subset[int(np.argmax(t_values))])
        running = max(running, p_step)
        p_values[worst] = running
        ranks[worst] = next_rank
        next_rank -= 1
        active.remove(worst)
    p_values[active[0]] = 1.0
    ranks[active[0]] = 1
    included = tuple(bool(value >= alpha) for value in p_values)
    return McsResult(
        tuple(names),
        tuple(float(value) for value in p_values),
        tuple(int(value) for value in ranks),
        included,
        observations,
    )


def panel_block_bootstrap(
    differences_by_day: dict[int, list[float]],
    resamples: int = BOOTSTRAP_RESAMPLES,
    block_length: float = BOOTSTRAP_BLOCK_LENGTH,
    seed: int = BOOTSTRAP_SEED,
) -> PanelBootstrapResult:
    days = sorted(day for day, values in differences_by_day.items() if values)
    series = np.array(
        [
            float(
                np.mean(
                    [value for value in differences_by_day[day] if np.isfinite(value)]
                    or [np.nan]
                )
            )
            for day in days
        ]
    )
    series = series[np.isfinite(series)]
    if len(series) < 2:
        return PanelBootstrapResult(
            float("nan"), 1.0, 1.0, float("nan"), float("nan"), len(series)
        )
    mean = float(series.mean())
    indices = stationary_bootstrap_indices(len(series), resamples, block_length, seed)
    boot_means = series[indices].mean(axis=1)
    centered = boot_means - mean
    return PanelBootstrapResult(
        mean,
        float(np.mean(centered >= mean)),
        float(np.mean(centered <= mean)),
        float(np.quantile(boot_means, 0.025)),
        float(np.quantile(boot_means, 0.975)),
        len(series),
    )


def qlike(realized: np.ndarray, forecasts: np.ndarray) -> np.ndarray:
    return qlike_losses(
        np.asarray(realized, dtype=float), np.asarray(forecasts, dtype=float)
    )


def secondary_errors(
    realized: np.ndarray, forecasts: np.ndarray
) -> tuple[float, float]:
    target = np.asarray(realized, dtype=float)
    predicted = np.asarray(forecasts, dtype=float)
    mse = float(np.mean((target - predicted) ** 2))
    mse_log = float(np.mean((np.log(target) - np.log(predicted)) ** 2))
    return mse, mse_log


def var_score(
    returns: np.ndarray,
    value_at_risk: np.ndarray,
    expected_shortfall: np.ndarray,
    violations: np.ndarray,
    level: float,
) -> tuple[VarScore, np.ndarray]:
    coverage = coverage_test(np.asarray(violations, dtype=bool), level)
    values = np.asarray(value_at_risk, dtype=float)
    shortfalls = np.asarray(expected_shortfall, dtype=float)
    losses = fz0_losses(
        np.asarray(returns, dtype=float), values, shortfalls, 1.0 - level
    )
    finite = losses[np.isfinite(losses)]
    invariant = int(
        np.sum(
            ~(
                np.isfinite(values)
                & np.isfinite(shortfalls)
                & (values > 0)
                & (values <= shortfalls)
            )
        )
    )
    score = VarScore(
        observations=coverage.observations,
        violations=coverage.violations,
        violation_rate=coverage.violation_rate,
        kupiec_p=coverage.kupiec_p_value,
        christoffersen_p=coverage.independence_p_value,
        conditional_p=coverage.conditional_p_value,
        passes=coverage.kupiec_p_value >= SIGNIFICANCE
        and coverage.independence_p_value >= SIGNIFICANCE,
        fz0_mean=float(finite.mean()) if len(finite) else None,
        invariant_violations=invariant,
    )
    return score, losses
