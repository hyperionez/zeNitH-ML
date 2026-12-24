import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ml_worker.risk.var import (
    ACI_GAMMA,
    ACI_MAX_ALPHA,
    ACI_MIN_ALPHA,
    CoverageTest,
    coverage_test,
)

EPSILON = 1e-12
STEPS = 7
TEST_DAYS = 365
TEST_ORIGINS = TEST_DAYS + STEPS - 1
SMEARING_WINDOW = 250
SMEARING_MIN_COUNT = 60
SMEARING_CLIP = 4.0
MIN_CONTEXT_DAYS = 64
MIN_VALID_PATH_SHARE = 0.8
QUANTILE_INTEGRAL_LOW = 0.01
QUANTILE_INTEGRAL_HIGH = 0.99
ENSEMBLE_WEIGHT = 0.5


@dataclass(frozen=True)
class StepVariances:
    origins: np.ndarray
    variances: np.ndarray
    failed: np.ndarray


@dataclass(frozen=True)
class HorizonPath:
    horizon: int
    origins: np.ndarray
    forecasts: np.ndarray
    failed: int


@dataclass(frozen=True)
class PathVariances:
    path_return: np.ndarray
    parkinson: np.ndarray
    valid_paths: int
    failed: bool


@dataclass(frozen=True)
class DirectVarBacktest:
    level: float
    origins: np.ndarray
    value_at_risk: np.ndarray
    expected_shortfall: np.ndarray
    alphas: np.ndarray
    violations: np.ndarray
    coverage: CoverageTest


def log_realized_variance(realized_variance: np.ndarray) -> np.ndarray:
    return np.log(np.asarray(realized_variance, dtype=float) + EPSILON)


def context_window(values: np.ndarray, origin: int, length: int) -> np.ndarray:
    return np.asarray(values[max(0, origin - length) : origin], dtype=float)


def sweep_start(total_days: int) -> int:
    return max(
        MIN_CONTEXT_DAYS, (total_days - TEST_ORIGINS) - SMEARING_WINDOW - (STEPS - 1)
    )


def test_origins(total_days: int, horizon: int) -> np.ndarray:
    return np.arange(total_days - TEST_DAYS - horizon + 1, total_days - horizon + 1)


def union_test_origins(total_days: int) -> np.ndarray:
    return np.arange(total_days - TEST_ORIGINS, total_days)


def pad_left_with_mask(
    values: np.ndarray, length: int
) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=float)
    if len(array) == 0:
        raise ValueError("cannot pad an empty context")
    if len(array) >= length:
        return array[-length:].copy(), np.ones(length, dtype=float)
    pad = length - len(array)
    padded = np.concatenate([np.full(pad, array[0]), array])
    mask = np.concatenate([np.zeros(pad), np.ones(len(array))])
    return padded, mask


def duan_smearing_variances(
    log_targets: np.ndarray,
    origins: np.ndarray,
    predictions: np.ndarray,
    window: int = SMEARING_WINDOW,
    min_count: int = SMEARING_MIN_COUNT,
    clip: float = SMEARING_CLIP,
) -> StepVariances:
    targets = np.asarray(log_targets, dtype=float)
    origin_array = np.asarray(origins, dtype=np.int64)
    predicted = np.asarray(predictions, dtype=float)
    if predicted.shape != (len(origin_array), STEPS):
        raise ValueError("predictions must have shape (origins, 7)")
    if len(origin_array) == 0:
        return StepVariances(
            origin_array, np.empty((0, STEPS)), np.empty((0, STEPS), dtype=bool)
        )
    if np.any(np.diff(origin_array) != 1):
        raise ValueError("origins must be contiguous")
    start = int(origin_array[0])
    count = len(origin_array)
    residuals = np.full((count, STEPS), np.nan)
    for step in range(1, STEPS + 1):
        target_index = origin_array + step - 1
        inside = target_index < len(targets)
        residuals[inside, step - 1] = (
            targets[target_index[inside]] - predicted[inside, step - 1]
        )
    variances = np.full((count, STEPS), np.nan)
    failed = np.zeros((count, STEPS), dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        for row, origin in enumerate(origin_array):
            for step in range(1, STEPS + 1):
                low = max(start, int(origin) - step - window + 1)
                high = int(origin) - step
                factor = 1.0
                if high >= low:
                    block = residuals[low - start : high - start + 1, step - 1]
                    block = block[np.isfinite(block)]
                    if len(block) >= min_count:
                        factor = float(np.mean(np.exp(np.clip(block, -clip, clip))))
                value = predicted[row, step - 1]
                scaled = (
                    math.exp(value) * factor
                    if np.isfinite(value) and value < 700
                    else math.inf
                )
                if not np.isfinite(scaled):
                    failed[row, step - 1] = True
                    continue
                variances[row, step - 1] = max(scaled - EPSILON, EPSILON)
    return StepVariances(origin_array, variances, failed)


def horizon_paths(
    origins: np.ndarray, variances: np.ndarray, failed: np.ndarray, total_days: int
) -> tuple[HorizonPath, HorizonPath]:
    origin_array = np.asarray(origins, dtype=np.int64)
    position = {int(origin): index for index, origin in enumerate(origin_array)}
    paths = []
    for horizon in (1, STEPS):
        kept_origins: list[int] = []
        kept_values: list[float] = []
        failures = 0
        for origin in test_origins(total_days, horizon):
            index = position.get(int(origin))
            if index is None:
                failures += 1
                continue
            steps = variances[index, :horizon]
            if failed[index, :horizon].any() or not np.isfinite(steps).all():
                failures += 1
                continue
            total = float(np.sum(steps))
            if not np.isfinite(total) or total <= 0:
                failures += 1
                continue
            kept_origins.append(int(origin))
            kept_values.append(total)
        paths.append(
            HorizonPath(
                horizon,
                np.array(kept_origins, dtype=np.int64),
                np.array(kept_values),
                failures,
            )
        )
    return paths[0], paths[1]


def kronos_path_variances(
    paths: np.ndarray, last_close: float, min_share: float = MIN_VALID_PATH_SHARE
) -> PathVariances:
    array = np.asarray(paths, dtype=float)
    if array.ndim != 3 or array.shape[1] != STEPS or array.shape[2] < 4:
        raise ValueError("paths must have shape (samples, 7, >=4)")
    samples = array.shape[0]
    highs, lows, closes = array[:, :, 1], array[:, :, 2], array[:, :, 3]
    valid = (
        np.isfinite(array[:, :, :4]).all(axis=(1, 2))
        & (closes > 0).all(axis=1)
        & (highs > 0).all(axis=1)
        & (lows > 0).all(axis=1)
        & (highs >= lows).all(axis=1)
    )
    valid_count = int(valid.sum())
    needed = math.ceil(min_share * samples)
    empty = np.full(STEPS, np.nan)
    if (
        valid_count < needed
        or valid_count == 0
        or not np.isfinite(last_close)
        or last_close <= 0
    ):
        return PathVariances(empty, empty.copy(), valid_count, True)
    kept_closes = closes[valid]
    previous = np.concatenate(
        [np.full((valid_count, 1), last_close), kept_closes[:, :-1]], axis=1
    )
    log_returns = np.log(kept_closes / previous)
    path_return = np.maximum(np.mean(log_returns**2, axis=0), EPSILON)
    log_ranges = np.log(highs[valid] / lows[valid])
    parkinson = np.maximum(
        np.mean(log_ranges**2 / (4.0 * math.log(2.0)), axis=0), EPSILON
    )
    failed = not (np.isfinite(path_return).all() and np.isfinite(parkinson).all())
    return PathVariances(path_return, parkinson, valid_count, failed)


def sorted_quantiles(quantiles: np.ndarray) -> np.ndarray:
    return np.sort(np.asarray(quantiles, dtype=float), axis=-1)


def quantile_variance_trapezoid(
    levels: np.ndarray, quantiles: np.ndarray
) -> tuple[np.ndarray, bool]:
    grid = np.asarray(levels, dtype=float)
    values = sorted_quantiles(quantiles)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[-1] != len(grid) or not np.isfinite(values).all():
        return np.full(values.shape[0], np.nan), True
    widths = np.diff(grid)
    means = np.sum((values[:, :-1] + values[:, 1:]) / 2.0 * widths, axis=1)
    centered = (values - means[:, None]) ** 2
    variances = np.sum((centered[:, :-1] + centered[:, 1:]) / 2.0 * widths, axis=1)
    variances = np.maximum(variances, EPSILON)
    return variances, not np.isfinite(variances).all()


def quantile_integral_variance(
    levels: np.ndarray, log_quantiles: np.ndarray
) -> np.ndarray:
    grid = np.asarray(levels, dtype=float)
    values = sorted_quantiles(log_quantiles)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    inside = (grid >= QUANTILE_INTEGRAL_LOW - 1e-12) & (
        grid <= QUANTILE_INTEGRAL_HIGH + 1e-12
    )
    sub_grid = grid[inside]
    with np.errstate(over="ignore", invalid="ignore"):
        exponentials = np.exp(values[:, inside])
        widths = np.diff(sub_grid)
        integral = np.sum(
            (exponentials[:, :-1] + exponentials[:, 1:]) / 2.0 * widths, axis=1
        )
        result = integral / (QUANTILE_INTEGRAL_HIGH - QUANTILE_INTEGRAL_LOW)
    return np.where(np.isfinite(result), np.maximum(result, EPSILON), np.nan)


def direct_var_es(
    levels: np.ndarray, step_one: np.ndarray, alpha: float
) -> tuple[float, float]:
    grid = np.asarray(levels, dtype=float)
    values = sorted_quantiles(step_one)
    quantile = float(np.interp(alpha, grid, values))
    value_at_risk = max(-quantile, EPSILON)
    below = grid < alpha
    tail_levels = np.concatenate([[0.0], grid[below], [alpha]])
    tail_values = np.concatenate([[values[0]], values[below], [quantile]])
    integral = float(np.trapezoid(tail_values, tail_levels))
    expected_shortfall = max(-integral / alpha, value_at_risk)
    return value_at_risk, expected_shortfall


def backtest_direct_quantile_var(
    returns: np.ndarray,
    origins: np.ndarray,
    levels: np.ndarray,
    step_one_quantiles: np.ndarray,
    level: float,
    gamma: float = ACI_GAMMA,
) -> DirectVarBacktest:
    returns = np.asarray(returns, dtype=float)
    origin_array = np.asarray(origins, dtype=np.int64)
    quantile_rows = np.asarray(step_one_quantiles, dtype=float)
    if len(origin_array) != len(quantile_rows):
        raise ValueError("origins and quantile rows differ in length")
    target = 1.0 - level
    alpha = target
    values, shortfalls, alphas, violations = [], [], [], []
    for origin, row in zip(origin_array, quantile_rows, strict=True):
        value_at_risk, expected_shortfall = direct_var_es(levels, row, alpha)
        violated = bool(returns[int(origin)] < -value_at_risk)
        values.append(value_at_risk)
        shortfalls.append(expected_shortfall)
        alphas.append(alpha)
        violations.append(violated)
        alpha = min(
            max(alpha + gamma * (target - float(violated)), ACI_MIN_ALPHA),
            ACI_MAX_ALPHA,
        )
    flags = np.array(violations, dtype=bool)
    return DirectVarBacktest(
        level,
        origin_array,
        np.array(values),
        np.array(shortfalls),
        np.array(alphas),
        flags,
        coverage_test(flags, level),
    )


def ensemble_path(
    horizon: int,
    first: tuple[np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray],
    expected_origins: Sequence[int],
) -> HorizonPath:
    first_map = {
        int(origin): float(value) for origin, value in zip(*first, strict=True)
    }
    second_map = {
        int(origin): float(value) for origin, value in zip(*second, strict=True)
    }
    kept_origins: list[int] = []
    kept_values: list[float] = []
    failures = 0
    for origin in expected_origins:
        left = first_map.get(int(origin))
        right = second_map.get(int(origin))
        if (
            left is None
            or right is None
            or not (np.isfinite(left) and np.isfinite(right))
            or left <= 0
            or right <= 0
        ):
            failures += 1
            continue
        kept_origins.append(int(origin))
        kept_values.append(ENSEMBLE_WEIGHT * left + (1.0 - ENSEMBLE_WEIGHT) * right)
    return HorizonPath(
        horizon, np.array(kept_origins, dtype=np.int64), np.array(kept_values), failures
    )
