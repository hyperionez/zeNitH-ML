from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ml_worker.risk.models import EWMA_LAMBDA, EWMA_WARMUP_DAYS

LEVELS = (0.95, 0.99)
ACI_GAMMA = 0.005
ACI_MIN_ALPHA = 0.001
ACI_MAX_ALPHA = 0.5
MIN_RESIDUALS = 250


class VarError(RuntimeError):
    pass


@dataclass(frozen=True)
class VarEstimate:
    level: float
    alpha_used: float
    value_at_risk: float
    expected_shortfall: float


@dataclass(frozen=True)
class CoverageTest:
    observations: int
    violations: int
    violation_rate: float
    kupiec_statistic: float
    kupiec_p_value: float
    independence_statistic: float
    independence_p_value: float
    conditional_statistic: float
    conditional_p_value: float


@dataclass(frozen=True)
class VarBacktest:
    level: float
    estimates: tuple[VarEstimate, ...]
    violations: np.ndarray
    coverage: CoverageTest

    def metrics(self) -> dict[str, object]:
        coverage = self.coverage
        return {
            "level": self.level,
            "observations": coverage.observations,
            "violations": coverage.violations,
            "violation_rate": _finite(coverage.violation_rate),
            "expected_rate": round(1.0 - self.level, 6),
            "kupiec_statistic": _finite(coverage.kupiec_statistic),
            "kupiec_p_value": _finite(coverage.kupiec_p_value),
            "christoffersen_statistic": _finite(coverage.independence_statistic),
            "christoffersen_p_value": _finite(coverage.independence_p_value),
            "conditional_statistic": _finite(coverage.conditional_statistic),
            "conditional_p_value": _finite(coverage.conditional_p_value),
            "mean_var": _finite(
                float(np.mean([estimate.value_at_risk for estimate in self.estimates]))
            ),
        }


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _check_level(level: float) -> None:
    if not np.isfinite(level) or not 0.5 <= level < 1.0:
        raise VarError("level must be in [0.5, 1)")


def _check_gamma(gamma: float) -> None:
    if not np.isfinite(gamma) or not 0.0 <= gamma < 1.0:
        raise VarError("gamma must be in [0, 1)")


def _finite_array(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise VarError(f"{name} must be finite")
    return array


def ewma_standardized_residuals(returns: np.ndarray) -> np.ndarray:
    returns = _finite_array(returns, "returns")
    if len(returns) <= EWMA_WARMUP_DAYS:
        return np.array([])
    variance = float(np.mean(returns[:EWMA_WARMUP_DAYS] ** 2))
    residuals = []
    for value in returns[EWMA_WARMUP_DAYS:]:
        if variance > 0:
            residuals.append(value / np.sqrt(variance))
        variance = EWMA_LAMBDA * variance + (1.0 - EWMA_LAMBDA) * value * value
    result = np.array(residuals, dtype=float)
    if not np.isfinite(result).all():
        raise VarError("standardized residuals overflowed")
    return result


def estimate_var(
    residuals: np.ndarray, variance_forecast: float, level: float, alpha: float | None = None
) -> VarEstimate:
    _check_level(level)
    residuals = _finite_array(residuals, "residuals")
    if len(residuals) < MIN_RESIDUALS:
        raise VarError("not enough standardized residuals")
    if not np.isfinite(variance_forecast) or variance_forecast <= 0:
        raise VarError("variance forecast must be positive")
    if alpha is not None and not np.isfinite(alpha):
        raise VarError("alpha must be finite")
    tail = 1.0 - level if alpha is None else alpha
    tail = min(max(tail, ACI_MIN_ALPHA), ACI_MAX_ALPHA)
    quantile = float(np.quantile(residuals, tail, method="linear"))
    beyond = residuals[residuals <= quantile]
    shortfall = float(beyond.mean()) if len(beyond) else quantile
    sigma = float(np.sqrt(variance_forecast))
    value_at_risk = max(-quantile * sigma, 0.0)
    expected_shortfall = max(-shortfall * sigma, 0.0)
    if not (np.isfinite(value_at_risk) and np.isfinite(expected_shortfall)):
        raise VarError("VaR overflowed")
    return VarEstimate(
        level=level,
        alpha_used=tail,
        value_at_risk=value_at_risk,
        expected_shortfall=expected_shortfall,
    )


def _likelihood(probability: float, hits: int, misses: int) -> float:
    total = 0.0
    if hits:
        total += hits * np.log(probability) if probability > 0 else -np.inf
    if misses:
        total += misses * np.log1p(-probability) if probability < 1 else -np.inf
    return total


def coverage_test(violations: Sequence[bool], level: float) -> CoverageTest:
    _check_level(level)
    hits = np.asarray(violations, dtype=bool)
    count = len(hits)
    if count < 2:
        raise VarError("need at least two observations for a coverage test")
    expected = 1.0 - level
    violated = int(hits.sum())
    observed = violated / count
    kupiec = -2.0 * (
        _likelihood(expected, violated, count - violated)
        - _likelihood(observed, violated, count - violated)
    )
    previous, current = hits[:-1], hits[1:]
    n00 = int(np.sum(~previous & ~current))
    n01 = int(np.sum(~previous & current))
    n10 = int(np.sum(previous & ~current))
    n11 = int(np.sum(previous & current))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    independence = -2.0 * (
        _likelihood(pi, n01 + n11, n00 + n10)
        - _likelihood(pi01, n01, n00)
        - _likelihood(pi11, n11, n10)
    )
    kupiec = max(float(kupiec), 0.0) + 0.0
    independence = max(float(independence), 0.0) + 0.0
    conditional = kupiec + independence
    return CoverageTest(
        observations=count,
        violations=violated,
        violation_rate=observed,
        kupiec_statistic=kupiec,
        kupiec_p_value=float(stats.chi2.sf(kupiec, df=1)),
        independence_statistic=independence,
        independence_p_value=float(stats.chi2.sf(independence, df=1)),
        conditional_statistic=conditional,
        conditional_p_value=float(stats.chi2.sf(conditional, df=2)),
    )


def backtest_var(
    returns: np.ndarray,
    origins: np.ndarray,
    variance_forecasts: np.ndarray,
    level: float,
    gamma: float = ACI_GAMMA,
) -> VarBacktest:
    _check_level(level)
    _check_gamma(gamma)
    returns = _finite_array(returns, "returns")
    if len(origins) != len(variance_forecasts):
        raise VarError("origins and forecasts differ in length")
    indexes = np.asarray(origins)
    if len(indexes) and (
        not np.issubdtype(indexes.dtype, np.integer)
        or indexes.min() < 0
        or indexes.max() >= len(returns)
    ):
        raise VarError("origins must be valid day indexes")
    target = 1.0 - level
    alpha = target
    estimates: list[VarEstimate] = []
    violations: list[bool] = []
    for origin, forecast in zip(origins, variance_forecasts, strict=True):
        index = int(origin)
        residuals = ewma_standardized_residuals(returns[:index])
        estimate = estimate_var(residuals, float(forecast), level, alpha)
        violated = bool(returns[index] < -estimate.value_at_risk)
        estimates.append(estimate)
        violations.append(violated)
        alpha = alpha + gamma * (target - float(violated))
        alpha = min(max(alpha, ACI_MIN_ALPHA), ACI_MAX_ALPHA)
    flags = np.array(violations, dtype=bool)
    return VarBacktest(level, tuple(estimates), flags, coverage_test(flags, level))


def next_alpha(violations: Sequence[bool], level: float, gamma: float = ACI_GAMMA) -> float:
    _check_level(level)
    _check_gamma(gamma)
    target = 1.0 - level
    alpha = target
    for violated in violations:
        alpha = min(max(alpha + gamma * (target - float(violated)), ACI_MIN_ALPHA), ACI_MAX_ALPHA)
    return alpha
