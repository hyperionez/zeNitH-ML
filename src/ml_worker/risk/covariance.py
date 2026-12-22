import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from uuid import UUID

import numpy as np
from scipy import optimize

from ml_worker.risk.models import EWMA_LAMBDA, EWMA_WARMUP_DAYS
from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries

SAMPLE_WINDOW_DAYS = 90
MIN_CORE_DAYS = 730
MIN_SHORT_DAYS = 60
SHORT_SHRINK_DAYS = 730
MIN_PAIR_DAYS = 3
MAX_SNAPSHOT_ASSETS = 64
PSD_MIN_EIGENVALUE = 1e-6
DEGENERATE_TOLERANCE = 1e-15
DCC_MIN_A = 1e-4
DCC_MAX_PERSISTENCE = 0.999
DCC_START = (0.97, 0.03)
METHOD_SAMPLE = "sample_90d"
METHOD_LW_CC = "lw_cc"
METHOD_DCC = "dcc_garch_lw_cc"
METHODS = (METHOD_SAMPLE, METHOD_LW_CC, METHOD_DCC)
FHS_DIRECT = "direct"
FHS_CHOLESKY = "cholesky_recolored"
FHS_MODES = (FHS_DIRECT, FHS_CHOLESKY)
TIER_CORE = "core"
TIER_SHORT = "short_history"
MARKET_ASSET = "MARKET"
COVARIANCE_TASK = "covariance"


class CovarianceError(RuntimeError):
    pass


@dataclass(frozen=True)
class AlignedReturns:
    assets: tuple[str, ...]
    days: tuple[date, ...]
    returns: np.ndarray

    def snapshot_hash(self) -> bytes:
        digest = hashlib.sha256()
        for asset in self.assets:
            digest.update(asset.encode("ascii"))
            digest.update(b"\0")
        for day in self.days:
            digest.update(day.toordinal().to_bytes(4, "big"))
        digest.update(np.ascontiguousarray(self.returns, dtype="<f8").tobytes())
        return digest.digest()


@dataclass(frozen=True)
class StandardizedReturns:
    residuals: np.ndarray
    variances: np.ndarray


@dataclass(frozen=True)
class LwCcEstimate:
    correlation: np.ndarray
    delta: float
    r_bar: float


@dataclass(frozen=True)
class DccEstimate:
    a: float
    b: float
    converged: bool


@dataclass(frozen=True)
class CorrelationSnapshotDraft:
    as_of_date: date
    model_run_id: UUID
    method: str
    assets: tuple[str, ...]
    asset_tiers: tuple[str, ...]
    matrix_upper: tuple[float, ...]
    fallback_reason: str | None
    metadata: dict[str, object] = field(default_factory=dict)


def align_returns(series_map: Mapping[str, DailySeries], assets: Sequence[str]) -> AlignedReturns:
    if not assets:
        raise CovarianceError("no assets to align")
    common = set(series_map[assets[0]].days)
    for asset in assets[1:]:
        common &= set(series_map[asset].days)
    days = tuple(sorted(common))
    columns = []
    for asset in assets:
        series = series_map[asset]
        index = {day: position for position, day in enumerate(series.days)}
        columns.append(series.returns[[index[day] for day in days]])
    matrix = np.column_stack(columns) if days else np.empty((0, len(assets)))
    return AlignedReturns(tuple(assets), days, matrix)


def _common_count(series_map: Mapping[str, DailySeries], assets: Sequence[str]) -> int:
    common = set(series_map[assets[0]].days)
    for asset in assets[1:]:
        common &= set(series_map[asset].days)
    return len(common)


def align_core(
    series_map: Mapping[str, DailySeries], min_core_days: int = MIN_CORE_DAYS
) -> AlignedReturns:
    eligible = [asset for asset, series in series_map.items() if len(series) >= min_core_days]
    eligible.sort(key=lambda asset: (-len(series_map[asset]), asset))
    candidates = sorted(eligible[:MAX_SNAPSHOT_ASSETS])
    while len(candidates) >= 2:
        if _common_count(series_map, candidates) >= min_core_days:
            return align_returns(series_map, candidates)
        dropped = max(
            candidates,
            key=lambda asset: (
                _common_count(series_map, [other for other in candidates if other != asset]),
                asset,
            ),
        )
        candidates.remove(dropped)
    raise CovarianceError("fewer than two core assets share enough history")


def standardize_returns(returns: np.ndarray) -> StandardizedReturns:
    days, count = returns.shape
    if days <= EWMA_WARMUP_DAYS or count == 0 or not np.isfinite(returns).all():
        raise CovarianceError("not enough finite returns to standardize")
    variance = np.mean(returns[:EWMA_WARMUP_DAYS] ** 2, axis=0)
    residuals = np.empty((days - EWMA_WARMUP_DAYS, count))
    variances = np.empty((days - EWMA_WARMUP_DAYS + 1, count))
    for offset, day in enumerate(range(EWMA_WARMUP_DAYS, days)):
        floored = np.maximum(variance, VARIANCE_FLOOR)
        variances[offset] = floored
        residuals[offset] = returns[day] / np.sqrt(floored)
        variance = EWMA_LAMBDA * variance + (1.0 - EWMA_LAMBDA) * returns[day] ** 2
    variances[-1] = np.maximum(variance, VARIANCE_FLOOR)
    if not (np.isfinite(residuals).all() and np.isfinite(variances).all()):
        raise CovarianceError("standardized residuals overflowed")
    return StandardizedReturns(residuals, variances)


def pack_upper_triangle(matrix: np.ndarray) -> np.ndarray:
    rows, columns = np.triu_indices(matrix.shape[0], k=1)
    return np.asarray(matrix[rows, columns], dtype=float)


def unpack_upper_triangle(count: int, upper: Sequence[float]) -> np.ndarray:
    values = np.asarray(upper, dtype=float)
    if count < 2 or len(values) != count * (count - 1) // 2:
        raise CovarianceError("upper triangle length does not match the asset count")
    if not np.isfinite(values).all() or (np.abs(values) > 1.0).any():
        raise CovarianceError("upper triangle values must be finite correlations")
    matrix = np.eye(count)
    rows, columns = np.triu_indices(count, k=1)
    matrix[rows, columns] = values
    matrix[columns, rows] = values
    return matrix


def to_correlation(covariance: np.ndarray) -> np.ndarray:
    scale = np.sqrt(np.diag(covariance))
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise CovarianceError("covariance has a non-positive diagonal")
    matrix = covariance / np.outer(scale, scale)
    matrix = np.clip((matrix + matrix.T) / 2.0, -1.0, 1.0)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def project_to_psd_correlation(
    matrix: np.ndarray, min_eigenvalue: float = PSD_MIN_EIGENVALUE
) -> tuple[np.ndarray, float, bool]:
    symmetric = (np.asarray(matrix, dtype=float) + np.asarray(matrix, dtype=float).T) / 2.0
    if not np.isfinite(symmetric).all():
        raise CovarianceError("correlation matrix is not finite")
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    smallest = float(eigenvalues.min())
    if smallest >= min_eigenvalue:
        projected = symmetric
        changed = False
    else:
        clipped = np.maximum(eigenvalues, min_eigenvalue)
        projected = (eigenvectors * clipped) @ eigenvectors.T
        changed = True
    projected = to_correlation(projected)
    if float(np.linalg.eigvalsh(projected).min()) <= 0.0:
        raise CovarianceError("correlation matrix is not positive definite after projection")
    return projected, smallest, changed


def sample_correlation(returns: np.ndarray, window: int = SAMPLE_WINDOW_DAYS) -> np.ndarray:
    recent = returns[-window:]
    if len(recent) < 2:
        raise CovarianceError("not enough days for a sample correlation")
    centered = recent - recent.mean(axis=0)
    return to_correlation(centered.T @ centered / len(recent))


def ledoit_wolf_constant_corr(returns: np.ndarray) -> LwCcEstimate:
    observations, count = returns.shape
    if observations < 2 or count < 2 or not np.isfinite(returns).all():
        raise CovarianceError("not enough data for Ledoit-Wolf shrinkage")
    centered = returns - returns.mean(axis=0)
    sample = centered.T @ centered / observations
    deviations = np.sqrt(np.diag(sample))
    if (deviations <= 0).any():
        raise CovarianceError("a series has zero variance")
    correlation = sample / np.outer(deviations, deviations)
    r_bar = float((correlation.sum() - count) / (count * (count - 1)))
    target = r_bar * np.outer(deviations, deviations)
    np.fill_diagonal(target, np.diag(sample))
    squared = centered**2
    pi_matrix = squared.T @ squared / observations - sample**2
    pi_hat = float(pi_matrix.sum())
    theta = (centered**3).T @ centered / observations - np.diag(sample)[:, None] * sample
    np.fill_diagonal(theta, 0.0)
    ratio = deviations[None, :] / deviations[:, None]
    rho_hat = float(np.trace(pi_matrix)) + r_bar * float((ratio * theta).sum())
    gamma_hat = float(np.sum((target - sample) ** 2))
    if gamma_hat <= DEGENERATE_TOLERANCE:
        delta = 1.0
    else:
        delta = float(np.clip((pi_hat - rho_hat) / gamma_hat / observations, 0.0, 1.0))
    shrunk = delta * target + (1.0 - delta) * sample
    return LwCcEstimate(to_correlation(shrunk), delta, r_bar)


def _normalized(q_matrix: np.ndarray) -> np.ndarray:
    scale = 1.0 / np.sqrt(np.diag(q_matrix))
    return q_matrix * np.outer(scale, scale)


def _dcc_objective(parameters: np.ndarray, residuals: np.ndarray, q_bar: np.ndarray) -> float:
    persistence, share = float(parameters[0]), float(parameters[1])
    a = persistence * share
    b = persistence - a
    intercept = (1.0 - a - b) * q_bar
    q_matrix = q_bar.copy()
    total = 0.0
    for shock in residuals:
        correlation = _normalized(q_matrix)
        try:
            lower = np.linalg.cholesky(correlation)
        except np.linalg.LinAlgError:
            return 1e12
        whitened = np.linalg.solve(lower, shock)
        total += 2.0 * float(np.log(np.diag(lower)).sum()) + float(whitened @ whitened)
        q_matrix = intercept + a * np.outer(shock, shock) + b * q_matrix
    return 0.5 * total if np.isfinite(total) else 1e12


def fit_dcc_garch(residuals: np.ndarray, q_bar: np.ndarray) -> DccEstimate:
    if len(residuals) < 2 or not np.isfinite(residuals).all():
        raise CovarianceError("not enough residuals for DCC")
    start = np.array([DCC_START[0] + DCC_START[1], DCC_START[1] / sum(DCC_START)])
    result = optimize.minimize(
        _dcc_objective,
        start,
        args=(residuals, q_bar),
        method="L-BFGS-B",
        bounds=[(1e-6, DCC_MAX_PERSISTENCE), (1e-6, 1.0 - 1e-6)],
    )
    persistence, share = (float(value) for value in result.x)
    a = persistence * share
    b = persistence - a
    finite = np.isfinite([a, b, float(result.fun)]).all()
    return DccEstimate(a, b, bool(result.success and finite))


def dcc_correlation_path(
    residuals: np.ndarray, q_bar: np.ndarray, a: float, b: float
) -> list[np.ndarray]:
    intercept = (1.0 - a - b) * q_bar
    q_matrix = q_bar.copy()
    path = [_normalized(q_matrix)]
    for shock in residuals:
        q_matrix = intercept + a * np.outer(shock, shock) + b * q_matrix
        path.append(_normalized(q_matrix))
    return path


def dcc_forecast(residuals: np.ndarray, q_bar: np.ndarray, a: float, b: float) -> np.ndarray:
    return dcc_correlation_path(residuals, q_bar, a, b)[-1]


def _pair_correlation(
    left: DailySeries, right: DailySeries, window: int | None
) -> tuple[float, int]:
    aligned = align_returns({left.asset: left, right.asset: right}, [left.asset, right.asset])
    returns = aligned.returns if window is None else aligned.returns[-window:]
    count = len(returns)
    if count < MIN_PAIR_DAYS:
        return 0.0, count
    deviations = returns.std(axis=0)
    if (deviations <= 0).any():
        return 0.0, count
    return float(np.corrcoef(returns.T)[0, 1]), count


def extend_with_short_history(
    core_assets: Sequence[str],
    core_correlation: np.ndarray,
    r_bar_core: float,
    series_map: Mapping[str, DailySeries],
    short_assets: Sequence[str],
    window: int | None = None,
) -> tuple[list[str], list[str], np.ndarray]:
    shrink_days = SHORT_SHRINK_DAYS if window is None else window
    assets = sorted([*core_assets, *short_assets])
    tiers = [TIER_CORE if asset in core_assets else TIER_SHORT for asset in assets]
    position = {asset: index for index, asset in enumerate(core_assets)}
    matrix = np.eye(len(assets))
    for row, left in enumerate(assets):
        for column in range(row + 1, len(assets)):
            right = assets[column]
            if left in position and right in position:
                value = float(core_correlation[position[left], position[right]])
            else:
                sample, overlap = _pair_correlation(series_map[left], series_map[right], window)
                weight = min(1.0, overlap / shrink_days) if overlap >= MIN_PAIR_DAYS else 0.0
                value = weight * sample + (1.0 - weight) * r_bar_core
            matrix[row, column] = matrix[column, row] = float(np.clip(value, -1.0, 1.0))
    return assets, tiers, matrix


def _mean_off_diagonal(matrix: np.ndarray) -> float:
    count = matrix.shape[0]
    return float((matrix.sum() - np.trace(matrix)) / (count * (count - 1)))


def forecast_daily_correlation(
    series_map: Mapping[str, DailySeries],
    method: str,
    fhs_mode: str,
    as_of_date: date,
    model_run_id: UUID,
    dcc_parameters: tuple[float, float] | None = None,
) -> CorrelationSnapshotDraft:
    if method not in METHODS:
        raise CovarianceError(f"unknown covariance method {method!r}")
    yesterday = as_of_date - timedelta(days=1)
    fresh = {
        asset: series
        for asset, series in series_map.items()
        if series.days and series.days[-1] == yesterday and len(series) >= MIN_SHORT_DAYS
    }
    core = align_core(fresh)
    standardized = standardize_returns(core.returns)
    metadata: dict[str, object] = {"core_common_days": len(core.days)}
    fallback_reason: str | None = None
    used = method
    if method == METHOD_SAMPLE:
        correlation = sample_correlation(core.returns)
    else:
        shrinkage = ledoit_wolf_constant_corr(standardized.residuals)
        metadata["lw_shrinkage_delta"] = shrinkage.delta
        metadata["lw_r_bar_core"] = shrinkage.r_bar
        correlation = shrinkage.correlation
        if method == METHOD_DCC:
            estimate = (
                DccEstimate(dcc_parameters[0], dcc_parameters[1], True)
                if dcc_parameters is not None
                else fit_dcc_garch(standardized.residuals, shrinkage.correlation)
            )
            if not estimate.converged:
                fallback_reason = "dcc_not_converged"
            elif estimate.a < DCC_MIN_A:
                fallback_reason = "dcc_degenerate_a"
            else:
                metadata["dcc_a"] = estimate.a
                metadata["dcc_b"] = estimate.b
                correlation = dcc_forecast(
                    standardized.residuals, shrinkage.correlation, estimate.a, estimate.b
                )
            if fallback_reason is not None:
                used = METHOD_LW_CC
    short_assets = [
        asset for asset in fresh if asset not in core.assets and len(fresh[asset]) >= MIN_SHORT_DAYS
    ]
    room = MAX_SNAPSHOT_ASSETS - len(core.assets)
    short_assets = sorted(short_assets, key=lambda asset: (-len(fresh[asset]), asset))[: max(room, 0)]
    assets, tiers, matrix = extend_with_short_history(
        core.assets,
        correlation,
        _mean_off_diagonal(correlation),
        fresh,
        short_assets,
        SAMPLE_WINDOW_DAYS if used == METHOD_SAMPLE else None,
    )
    projected, smallest, changed = project_to_psd_correlation(matrix)
    metadata["min_eigenvalue_before_psd"] = smallest
    metadata["psd_projected"] = changed
    metadata["fhs_mode"] = fhs_mode if used == METHOD_DCC and fhs_mode in FHS_MODES else FHS_DIRECT
    return CorrelationSnapshotDraft(
        as_of_date=as_of_date,
        model_run_id=model_run_id,
        method=used,
        assets=tuple(assets),
        asset_tiers=tuple(tiers),
        matrix_upper=tuple(float(value) for value in pack_upper_triangle(projected)),
        fallback_reason=fallback_reason,
        metadata={key: value for key, value in metadata.items() if _json_safe(value)},
    )


def _json_safe(value: object) -> bool:
    if isinstance(value, bool | int | str):
        return True
    return isinstance(value, float) and bool(np.isfinite(value))
