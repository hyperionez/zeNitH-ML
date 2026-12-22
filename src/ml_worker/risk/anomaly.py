import math
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import brentq

from ml_worker.risk.models import EWMA_LAMBDA, EWMA_WARMUP_DAYS
from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries
from ml_worker.risk.store import ModelRunRecord

ANOMALY_TASK = "market_anomaly"
ANOMALY_MODEL = "spot_dspot"
BASELINE_MODEL = "rolling_zscore"
SIGNAL_ABS_RETURN = "abs_return"
SIGNAL_VARIANCE_SURPRISE = "variance_surprise"
METHOD_SPOT = "spot"
METHOD_DSPOT = "dspot"
DIRECTION_UP = "up"
DIRECTION_DOWN = "down"
TARGET_Q = 0.01
CALIBRATION_DAYS = 250
INITIAL_QUANTILE = 0.95
DRIFT_WINDOW_DAYS = 20
MIN_INITIAL_PEAKS = 10
MIN_ANOMALY_DAYS = CALIBRATION_DAYS + 31
EXPONENTIAL_GAMMA = 1e-8
ROOT_GRID_POINTS = 64
ZSCORE_WINDOW_DAYS = 60
ZSCORE_LIMIT = 3.0
TAIL_LOSS_QUANTILE = 0.01
METHODS = (METHOD_SPOT, METHOD_DSPOT)
DEFAULT_METHODS = {SIGNAL_ABS_RETURN: METHOD_DSPOT, SIGNAL_VARIANCE_SURPRISE: METHOD_DSPOT}


class AnomalyError(RuntimeError):
    pass


@dataclass(frozen=True)
class MarketAnomalyDraft:
    anomaly_id: uuid.UUID
    asset: str
    day: date
    signal: str
    method: str
    observed_value: float
    threshold_zq: float
    target_q: float
    excess_ratio: float
    direction: str | None
    model_run_id: uuid.UUID


@dataclass(frozen=True)
class SpotCalibration:
    initial_threshold: float
    gamma: float
    sigma: float
    peaks: int
    observations: int
    fallback: bool


@dataclass(frozen=True)
class SpotStream:
    thresholds: np.ndarray
    alarms: np.ndarray
    calibration: SpotCalibration
    fallback_fits: int


def _log_likelihood(peaks: np.ndarray, gamma: float, sigma: float) -> float:
    if sigma <= 0.0 or not math.isfinite(sigma) or not math.isfinite(gamma):
        return -math.inf
    if abs(gamma) < EXPONENTIAL_GAMMA:
        return float(-len(peaks) * math.log(sigma) - peaks.sum() / sigma)
    scaled = 1.0 + gamma * peaks / sigma
    if np.any(scaled <= 0.0):
        return -math.inf
    return float(-len(peaks) * math.log(sigma) - (1.0 + 1.0 / gamma) * np.log(scaled).sum())


def _grimshaw_parameters(peaks: np.ndarray, root: float) -> tuple[float, float]:
    gamma = float(np.mean(np.log1p(root * peaks)))
    return gamma, gamma / root


def _roots(function, grid: np.ndarray) -> list[float]:
    values = [function(point) for point in grid]
    roots: list[float] = []
    for left, right, left_value, right_value in zip(grid, grid[1:], values, values[1:]):
        if not (math.isfinite(left_value) and math.isfinite(right_value)):
            continue
        if left_value == 0.0:
            roots.append(float(left))
        elif left_value * right_value < 0.0:
            roots.append(float(brentq(function, left, right)))
    return roots


def method_of_moments(peaks: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(peaks))
    variance = float(np.var(peaks))
    if mean <= 0.0 or variance <= 0.0:
        raise AnomalyError("peaks are degenerate")
    ratio = mean * mean / variance
    return 0.5 * (1.0 - ratio), 0.5 * mean * (ratio + 1.0)


def grimshaw_gpd_mle(peaks: Sequence[float]) -> tuple[float, float]:
    gamma, sigma, _ = _fit_gpd(np.asarray(peaks, dtype=float))
    return gamma, sigma


def _fit_gpd(peaks: np.ndarray) -> tuple[float, float, bool]:
    if peaks.size == 0 or not np.all(np.isfinite(peaks)) or np.any(peaks <= 0.0):
        raise AnomalyError("peaks must be positive and finite")
    mean, smallest, largest = float(peaks.mean()), float(peaks.min()), float(peaks.max())
    candidates = [(0.0, mean)]
    epsilon = min(1e-8, 0.5 / largest) / mean

    def equation(root: float) -> float:
        scaled = 1.0 + root * peaks
        if np.any(scaled <= 0.0):
            return math.nan
        return float(np.mean(1.0 / scaled) * (1.0 + np.mean(np.log(scaled))) - 1.0)

    lower = 1.0 / largest - epsilon
    upper = 2.0 * (mean - smallest) / (smallest * smallest)
    roots: list[float] = []
    if lower > epsilon:
        roots += _roots(equation, -np.geomspace(lower, epsilon, ROOT_GRID_POINTS))
    if upper > epsilon:
        roots += _roots(equation, np.geomspace(epsilon, upper, ROOT_GRID_POINTS))
    for root in roots:
        if abs(root) > 0.0:
            candidates.append(_grimshaw_parameters(peaks, root))
    scored = [(_log_likelihood(peaks, gamma, sigma), gamma, sigma) for gamma, sigma in candidates]
    best = max(scored, key=lambda item: item[0])
    if math.isfinite(best[0]):
        return best[1], best[2], False
    gamma, sigma = method_of_moments(peaks)
    return gamma, sigma, True


def spot_threshold(t: float, gamma: float, sigma: float, q: float, n: int, n_t: int) -> float:
    if n_t <= 0 or n <= 0:
        raise AnomalyError("threshold needs observations and peaks")
    if not all(math.isfinite(value) for value in (t, gamma, sigma, q)):
        raise AnomalyError("threshold inputs must be finite")
    if not 0.0 < q < 0.5 or sigma <= 0.0:
        raise AnomalyError("threshold needs 0 < q < 0.5 and a positive scale")
    ratio = q * n / n_t
    if abs(gamma) < EXPONENTIAL_GAMMA:
        threshold = t - sigma * math.log(ratio)
    else:
        try:
            threshold = t + sigma / gamma * (ratio ** (-gamma) - 1.0)
        except OverflowError as error:
            raise AnomalyError("threshold overflowed") from error
    if not math.isfinite(threshold):
        raise AnomalyError("threshold is not finite")
    return threshold


class _Spot:
    def __init__(self, calibration: np.ndarray, q: float, initial_quantile: float) -> None:
        if calibration.size == 0 or not np.all(np.isfinite(calibration)):
            raise AnomalyError("calibration values must be finite")
        if not (math.isfinite(q) and 0.0 < q < 0.5 and 0.0 < initial_quantile < 1.0):
            raise AnomalyError("stream needs 0 < q < 0.5 and 0 < initial quantile < 1")
        self.q = q
        self.t = float(np.quantile(calibration, initial_quantile))
        self.peaks = [float(value - self.t) for value in calibration if value > self.t]
        if len(self.peaks) < MIN_INITIAL_PEAKS:
            raise AnomalyError("not enough initial peaks")
        self.n = int(calibration.size)
        self.fallbacks = 0
        self._refit()
        self.calibration = SpotCalibration(
            self.t, self.gamma, self.sigma, len(self.peaks), self.n, self.fallbacks > 0
        )

    def _refit(self) -> None:
        self.gamma, self.sigma, fallback = _fit_gpd(np.asarray(self.peaks))
        self.fallbacks += int(fallback)
        self.z = spot_threshold(self.t, self.gamma, self.sigma, self.q, self.n, len(self.peaks))

    def step(self, value: float) -> tuple[float, bool]:
        threshold = self.z
        if value > threshold:
            return threshold, True
        self.n += 1
        if value > self.t:
            self.peaks.append(value - self.t)
            self._refit()
        else:
            self.z = spot_threshold(self.t, self.gamma, self.sigma, self.q, self.n, len(self.peaks))
        return threshold, False


def _validated(values: Sequence[float], minimum: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size <= minimum:
        raise AnomalyError("not enough values for the stream")
    if not np.all(np.isfinite(array)):
        raise AnomalyError("stream values must be finite")
    return array


def run_spot_stream(
    values: Sequence[float],
    n0: int = CALIBRATION_DAYS,
    q: float = TARGET_Q,
    initial_quantile: float = INITIAL_QUANTILE,
) -> SpotStream:
    array = _validated(values, n0)
    spot = _Spot(array[:n0], q, initial_quantile)
    thresholds = np.full(array.size, np.nan)
    alarms = np.zeros(array.size, dtype=bool)
    for index in range(n0, array.size):
        thresholds[index], alarms[index] = spot.step(float(array[index]))
    return SpotStream(thresholds, alarms, spot.calibration, spot.fallbacks)


def run_dspot_stream(
    values: Sequence[float],
    d: int = DRIFT_WINDOW_DAYS,
    n0: int = CALIBRATION_DAYS,
    q: float = TARGET_Q,
    initial_quantile: float = INITIAL_QUANTILE,
) -> SpotStream:
    array = _validated(values, d + n0)
    window = deque(array[:d].tolist(), maxlen=d)
    detrended = np.empty(n0)
    for offset in range(n0):
        value = float(array[d + offset])
        detrended[offset] = value - float(np.mean(window))
        window.append(value)
    spot = _Spot(detrended, q, initial_quantile)
    thresholds = np.full(array.size, np.nan)
    alarms = np.zeros(array.size, dtype=bool)
    for index in range(d + n0, array.size):
        value = float(array[index])
        level = float(np.mean(window))
        threshold, alarm = spot.step(value - level)
        thresholds[index], alarms[index] = threshold + level, alarm
        if not alarm:
            window.append(value)
    return SpotStream(thresholds, alarms, spot.calibration, spot.fallbacks)


def ewma_forecast_variances(returns: np.ndarray) -> np.ndarray:
    result = np.full(returns.size, np.nan)
    if returns.size <= EWMA_WARMUP_DAYS:
        return result
    variance = float(np.mean(returns[:EWMA_WARMUP_DAYS] ** 2))
    for index in range(EWMA_WARMUP_DAYS, returns.size):
        result[index] = max(variance, VARIANCE_FLOOR)
        value = float(returns[index])
        variance = EWMA_LAMBDA * variance + (1.0 - EWMA_LAMBDA) * value * value
    return result


def variance_surprise(series: DailySeries, forecast_variances: np.ndarray) -> np.ndarray:
    if forecast_variances.shape != series.realized_variance.shape:
        raise AnomalyError("forecast variances do not match the series")
    return series.realized_variance / forecast_variances


def _signal_values(
    series: DailySeries, forecast_variances: np.ndarray
) -> dict[str, tuple[int, np.ndarray]]:
    surprise = variance_surprise(series, forecast_variances)
    finite = np.isfinite(surprise)
    start = int(np.argmax(finite)) if finite.any() else surprise.size
    return {
        SIGNAL_ABS_RETURN: (0, np.abs(series.returns)),
        SIGNAL_VARIANCE_SURPRISE: (start, surprise[start:]),
    }


def _stream(method: str, values: np.ndarray) -> SpotStream:
    if method == METHOD_SPOT:
        return run_spot_stream(values)
    if method == METHOD_DSPOT:
        return run_dspot_stream(values)
    raise AnomalyError("unknown anomaly method")


def signal_methods(params: dict[str, object]) -> dict[str, str]:
    raw = params.get("signals")
    methods = dict(DEFAULT_METHODS)
    if isinstance(raw, dict):
        for signal in methods:
            if raw.get(signal) in METHODS:
                methods[signal] = str(raw[signal])
    return methods


def _draft(
    series: DailySeries,
    signal: str,
    method: str,
    stream: SpotStream,
    values: np.ndarray,
    model_run_id: uuid.UUID,
) -> MarketAnomalyDraft | None:
    if not stream.alarms[-1]:
        return None
    observed, threshold = float(values[-1]), float(stream.thresholds[-1])
    if not (math.isfinite(threshold) and threshold > 0.0 and observed > threshold):
        return None
    direction = None
    if signal == SIGNAL_ABS_RETURN:
        direction = DIRECTION_UP if series.returns[-1] > 0.0 else DIRECTION_DOWN
    return MarketAnomalyDraft(
        anomaly_id=uuid.uuid4(),
        asset=series.asset,
        day=series.days[-1],
        signal=signal,
        method=method,
        observed_value=observed,
        threshold_zq=threshold,
        target_q=TARGET_Q,
        excess_ratio=max(observed / threshold, 1.0),
        direction=direction,
        model_run_id=model_run_id,
    )


def detect_daily_market_anomalies(
    series: DailySeries,
    forecast_variances: np.ndarray,
    day: date,
    model_run_id: uuid.UUID,
    methods: dict[str, str] | None = None,
) -> list[MarketAnomalyDraft]:
    if not series.days or series.days[-1] != day:
        raise AnomalyError("series does not end on the observed day")
    chosen = methods or DEFAULT_METHODS
    drafts: list[MarketAnomalyDraft] = []
    for signal, (_, values) in _signal_values(series, forecast_variances).items():
        method = chosen.get(signal, DEFAULT_METHODS[signal])
        try:
            stream = _stream(method, values)
        except AnomalyError:
            continue
        draft = _draft(series, signal, method, stream, values, model_run_id)
        if draft is not None:
            drafts.append(draft)
    return drafts


def rolling_zscore_alarms(values: np.ndarray, window: int = ZSCORE_WINDOW_DAYS) -> np.ndarray:
    alarms = np.zeros(values.size, dtype=bool)
    for index in range(window, values.size):
        history = values[index - window : index]
        deviation = float(np.std(history))
        if deviation > 0.0:
            alarms[index] = abs(float(values[index]) - float(np.mean(history))) > ZSCORE_LIMIT * deviation
    return alarms


def _longest_run(alarms: np.ndarray) -> int:
    longest = current = 0
    for alarm in alarms:
        current = current + 1 if alarm else 0
        longest = max(longest, current)
    return longest


def _alarm_metrics(alarms: np.ndarray, tail_days: np.ndarray) -> dict[str, object]:
    rate = float(alarms.mean()) if alarms.size else math.nan
    tail = int(tail_days.sum())
    return {
        "alarm_rate": rate,
        "alarm_count": int(alarms.sum()),
        "longest_burst": _longest_run(alarms),
        "tail_recall": float((alarms & tail_days).sum() / tail) if tail else None,
        "within_band": bool(0.5 * TARGET_Q <= rate <= 2.0 * TARGET_Q),
    }


def _method_rank(metrics: dict[str, object]) -> tuple[int, float, int]:
    rate = metrics["alarm_rate"]
    distance = abs(float(rate) - TARGET_Q) if isinstance(rate, float) and math.isfinite(rate) else math.inf
    return (0 if metrics["within_band"] else 1, distance, int(metrics["longest_burst"]))


def evaluate_spot_vs_zscore(
    series: DailySeries, forecast_variances: np.ndarray
) -> dict[str, dict[str, object]]:
    metrics: dict[str, dict[str, object]] = {}
    for signal, (start, values) in _signal_values(series, forecast_variances).items():
        raw = series.returns[start:] if signal == SIGNAL_ABS_RETURN else values
        returns = series.returns[start:]
        zscore = rolling_zscore_alarms(raw)
        signal_metrics: dict[str, object] = {}
        ranks: dict[str, tuple[int, float, int]] = {}
        active_days = 0
        for method in METHODS:
            try:
                stream = _stream(method, values)
            except AnomalyError as error:
                signal_metrics[method] = {"skipped": str(error)}
                continue
            active = np.isfinite(stream.thresholds)
            active_returns = returns[active]
            tail_days = active_returns <= np.quantile(active_returns, TAIL_LOSS_QUANTILE)
            method_metrics = _alarm_metrics(stream.alarms[active], tail_days)
            method_metrics.update(
                days=int(active.sum()),
                gamma=stream.calibration.gamma,
                sigma=stream.calibration.sigma,
                initial_threshold=stream.calibration.initial_threshold,
                grimshaw_fallbacks=stream.fallback_fits,
                zscore_baseline=_alarm_metrics(zscore[active], tail_days),
            )
            signal_metrics[method] = method_metrics
            ranks[method] = _method_rank(method_metrics)
            active_days = max(active_days, int(active.sum()))
        selected = min(ranks, key=ranks.__getitem__) if ranks else DEFAULT_METHODS[signal]
        signal_metrics["selected"] = selected
        metrics[signal] = signal_metrics
    return metrics


def anomaly_model_run(series: DailySeries, commit: str) -> ModelRunRecord:
    variances = ewma_forecast_variances(series.returns)
    evaluation = evaluate_spot_vs_zscore(series, variances)
    selected = {signal: str(values["selected"]) for signal, values in evaluation.items()}
    return ModelRunRecord(
        task=ANOMALY_TASK,
        model=ANOMALY_MODEL,
        asset=series.asset,
        horizon_days=1,
        params={
            "target_q": TARGET_Q,
            "calibration_days": CALIBRATION_DAYS,
            "initial_quantile": INITIAL_QUANTILE,
            "drift_window_days": DRIFT_WINDOW_DAYS,
            "variance_model": "ewma",
            "ewma_lambda": EWMA_LAMBDA,
            "signals": selected,
        },
        data_snapshot=series.snapshot_hash(),
        git_commit=commit,
        metrics=_json_ready(evaluation),
        champion=True,
    )


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, float | np.floating):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, list | tuple):
        return [_json_ready(item) for item in value]
    return value
