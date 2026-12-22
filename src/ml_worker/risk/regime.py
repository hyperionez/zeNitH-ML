import argparse
import logging
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.stats import mannwhitneyu

from ml_worker.risk.evaluate import git_commit
from ml_worker.risk.history import HistoryError, validate_asset
from ml_worker.risk.series import DailySeries, daily_series
from ml_worker.risk.store import HistoryStoreError, ModelRunRecord, PostgresHistoryStore

REGIME_TASK = "regime"
REGIME_ASSET = "BTC"
METHOD_THRESHOLD = "vol_threshold_k2"
METHOD_HMM = "hmm_causal_k2"
METHOD_JUMP = "jump_model_k2"
METHOD_JUMP_K3 = "jump_model_k3"
METHODS = (METHOD_THRESHOLD, METHOD_HMM, METHOD_JUMP, METHOD_JUMP_K3)
LABEL_CALM = "calm"
LABEL_BULL = "bull"
LABEL_STRESS = "stress"
JUMP_PENALTY_GRID = (1.0, 5.0, 10.0, 25.0, 50.0, 100.0)
TEST_DAYS = 365
VALIDATION_DAYS = 365
MIN_TRAIN_DAYS = 365
DAYS_PER_YEAR = 365.0
MIN_TRANSITIONS_PER_YEAR = 2.0
MAX_TRANSITIONS_PER_YEAR = 8.0
SIGNIFICANCE = 0.05
FEATURE_WARMUP_DAYS = 60
FEATURE_COUNT = 6
SHORT_RETURN_SPAN = 5
LONG_RETURN_SPAN = 20
SHORT_DOWNSIDE_WINDOW = 10
LONG_DOWNSIDE_WINDOW = 20
VOL_BASELINE_SPAN = 60
RETURN_FEATURE = 1
LOG_VOL_FEATURE = 4
STRESS_FEATURES = (2, 3, 4)
VOL_EPSILON = 1e-8
STD_FLOOR = 1e-12
THRESHOLD_QUANTILE = 0.8
JUMP_STARTS = 10
JUMP_MAX_ITERATIONS = 100
HMM_MAX_ITERATIONS = 200
HMM_TOLERANCE = 1e-6
HMM_VARIANCE_FLOOR = 1e-4
HMM_STAY_PROBABILITY = 0.95
RANDOM_SEED = 7
MIN_REGIME_DAYS = FEATURE_WARMUP_DAYS - 1 + MIN_TRAIN_DAYS + VALIDATION_DAYS + TEST_DAYS
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ABORTED = 2

logger = logging.getLogger("ml_worker.risk")


class RegimeError(RuntimeError):
    pass


@dataclass(frozen=True)
class RegimeSnapshotDraft:
    as_of_date: date
    asset: str
    model_run_id: object
    method: str
    state_count: int
    state_label: str
    stress_prob: float
    state_probs: dict[str, float]
    jump_penalty: float | None


@dataclass(frozen=True)
class RegimeFeatures:
    days: tuple[date, ...]
    values: np.ndarray
    realized_variance: np.ndarray


@dataclass(frozen=True)
class RegimeEvalResult:
    champion: str
    jump_penalties: dict[str, float]
    model_metrics: dict[str, dict[str, object]]
    production_params: dict[str, dict[str, object]]
    data_snapshot: bytes
    test_days: int


def _ema(values: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    result = np.empty_like(values)
    result[0] = values[0]
    for index in range(1, len(values)):
        result[index] = alpha * values[index] + (1.0 - alpha) * result[index - 1]
    return result


def _downside_deviation(returns: np.ndarray, window: int) -> np.ndarray:
    losses = np.minimum(returns, 0.0) ** 2
    totals = np.concatenate(([0.0], np.cumsum(losses)))
    result = np.full(len(returns), np.nan)
    result[window - 1 :] = np.sqrt((totals[window:] - totals[:-window]) / window)
    return result


def causal_regime_features(series: DailySeries) -> RegimeFeatures:
    if len(series) < FEATURE_WARMUP_DAYS:
        raise RegimeError(f"{series.asset}: fewer than {FEATURE_WARMUP_DAYS} complete days")
    returns = np.asarray(series.returns, dtype=float)
    realized = np.asarray(series.realized_variance, dtype=float)
    volatility = np.sqrt(realized)
    columns = (
        _ema(returns, SHORT_RETURN_SPAN),
        _ema(returns, LONG_RETURN_SPAN),
        _downside_deviation(returns, SHORT_DOWNSIDE_WINDOW),
        _downside_deviation(returns, LONG_DOWNSIDE_WINDOW),
        np.log(volatility + VOL_EPSILON),
        np.log((volatility + VOL_EPSILON) / (_ema(volatility, VOL_BASELINE_SPAN) + VOL_EPSILON)),
    )
    values = np.column_stack(columns)
    start = FEATURE_WARMUP_DAYS - 1
    trimmed = values[start:]
    if not np.isfinite(trimmed).all():
        raise RegimeError(f"{series.asset}: regime features are not finite")
    return RegimeFeatures(series.days[start:], trimmed, realized[start:])


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        return cls(values.mean(axis=0), np.maximum(values.std(axis=0), STD_FLOOR))

    def apply(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.scale

    def params(self) -> dict[str, object]:
        return {"mean": [float(item) for item in self.mean], "scale": [float(item) for item in self.scale]}

    @classmethod
    def from_params(cls, params: dict[str, object]) -> "Standardizer":
        scale = _vector(params.get("scale"), FEATURE_COUNT)
        if (scale <= 0.0).any():
            raise RegimeError("stored regime scale must be positive")
        return cls(_vector(params.get("mean"), FEATURE_COUNT), scale)


def is_real_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _vector(raw: object, length: int) -> np.ndarray:
    if not isinstance(raw, list) or len(raw) != length or not all(is_real_number(item) for item in raw):
        raise RegimeError("stored regime parameters are malformed")
    values = np.array([float(item) for item in raw], dtype=float)
    if not np.isfinite(values).all():
        raise RegimeError("stored regime parameters are not finite")
    return values


def _matrix(raw: object, rows: int, columns: int) -> np.ndarray:
    if not isinstance(raw, list) or len(raw) != rows:
        raise RegimeError("stored regime parameters are malformed")
    return np.vstack([_vector(row, columns) for row in raw])


def _stress_score(centers: np.ndarray) -> np.ndarray:
    return centers[:, list(STRESS_FEATURES)].sum(axis=1)


def _state_labels(centers: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    order = np.argsort(_stress_score(centers), kind="stable")
    if len(centers) == 2:
        return order, (LABEL_CALM, LABEL_STRESS)
    stress = order[-1]
    rest = order[:-1]
    bull, calm = (
        (rest[0], rest[1])
        if centers[rest[0], RETURN_FEATURE] >= centers[rest[1], RETURN_FEATURE]
        else (rest[1], rest[0])
    )
    return np.array([calm, bull, stress]), (LABEL_CALM, LABEL_BULL, LABEL_STRESS)


def _transition_cost(state_count: int, penalty: float) -> np.ndarray:
    return penalty * (1.0 - np.eye(state_count))


def _squared_distances(values: np.ndarray, centers: np.ndarray) -> np.ndarray:
    differences = values[:, None, :] - centers[None, :, :]
    return 0.5 * np.sum(differences**2, axis=2)


def _viterbi(costs: np.ndarray, penalty: float) -> np.ndarray:
    length, state_count = costs.shape
    jumps = _transition_cost(state_count, penalty)
    value = costs[0].copy()
    pointers = np.zeros((length, state_count), dtype=int)
    for index in range(1, length):
        candidates = value[None, :] + jumps
        pointers[index] = np.argmin(candidates, axis=1)
        value = costs[index] + candidates[np.arange(state_count), pointers[index]]
        value -= value.min()
    states = np.empty(length, dtype=int)
    states[-1] = int(np.argmin(value))
    for index in range(length - 1, 0, -1):
        states[index - 1] = pointers[index, states[index]]
    return states


def _kmeans_plus_plus(values: np.ndarray, state_count: int, rng: np.random.Generator) -> np.ndarray:
    centers = [values[rng.integers(len(values))]]
    for _ in range(1, state_count):
        distances = np.min(_squared_distances(values, np.array(centers)), axis=1)
        total = distances.sum()
        if total <= 0:
            centers.append(values[rng.integers(len(values))])
            continue
        centers.append(values[rng.choice(len(values), p=distances / total)])
    return np.array(centers, dtype=float)


class VolThresholdRegime:
    state_count = 2

    def __init__(self, threshold: float = 0.0) -> None:
        self.name = METHOD_THRESHOLD
        self.threshold = threshold
        self.labels = (LABEL_CALM, LABEL_STRESS)
        self.jump_penalty: float | None = None

    def fit(self, values: np.ndarray) -> "VolThresholdRegime":
        self.threshold = float(np.quantile(values[:, LOG_VOL_FEATURE], THRESHOLD_QUANTILE))
        return self

    def predict(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        states = (values[:, LOG_VOL_FEATURE] > self.threshold).astype(int)
        probabilities = np.column_stack((1.0 - states, states)).astype(float)
        return states, probabilities

    def params(self) -> dict[str, object]:
        return {"threshold": self.threshold}

    @classmethod
    def from_params(cls, params: dict[str, object]) -> "VolThresholdRegime":
        threshold = params.get("threshold")
        if not is_real_number(threshold):
            raise RegimeError("stored regime threshold is malformed")
        return cls(float(threshold))


class CausalGaussianHmm:
    state_count = 2

    def __init__(self) -> None:
        self.name = METHOD_HMM
        self.labels = (LABEL_CALM, LABEL_STRESS)
        self.jump_penalty: float | None = None
        self.means = np.zeros((2, FEATURE_COUNT))
        self.variances = np.ones((2, FEATURE_COUNT))
        self.transition = np.full((2, 2), 0.5)
        self.initial = np.full(2, 0.5)

    def _log_emissions(self, values: np.ndarray) -> np.ndarray:
        differences = values[:, None, :] - self.means[None, :, :]
        return -0.5 * np.sum(
            np.log(2.0 * np.pi * self.variances)[None, :, :]
            + differences**2 / self.variances[None, :, :],
            axis=2,
        )

    def fit(self, values: np.ndarray) -> "CausalGaussianHmm":
        score = values[:, list(STRESS_FEATURES)].sum(axis=1)
        split = score > np.median(score)
        for state, mask in enumerate((~split, split)):
            members = values[mask] if mask.any() else values
            self.means[state] = members.mean(axis=0)
            self.variances[state] = np.maximum(members.var(axis=0), HMM_VARIANCE_FLOOR)
        self.transition = np.array(
            [[HMM_STAY_PROBABILITY, 1 - HMM_STAY_PROBABILITY], [1 - HMM_STAY_PROBABILITY, HMM_STAY_PROBABILITY]]
        )
        self.initial = np.full(2, 0.5)
        previous = -np.inf
        for _ in range(HMM_MAX_ITERATIONS):
            log_b = self._log_emissions(values)
            log_alpha, log_likelihood = self._forward(log_b)
            log_beta = self._backward(log_b)
            log_gamma = log_alpha + log_beta
            log_gamma -= _logsumexp(log_gamma, axis=1)[:, None]
            gamma = np.exp(log_gamma)
            log_transition = np.log(self.transition)
            log_xi = (
                log_alpha[:-1, :, None]
                + log_transition[None, :, :]
                + log_b[1:, None, :]
                + log_beta[1:, None, :]
            )
            log_xi -= _logsumexp(log_xi.reshape(len(values) - 1, -1), axis=1)[:, None, None]
            xi = np.exp(log_xi).sum(axis=0)
            self.initial = np.clip(gamma[0], 1e-6, None) / np.clip(gamma[0], 1e-6, None).sum()
            self.transition = np.clip(xi, 1e-9, None) / np.clip(xi, 1e-9, None).sum(axis=1, keepdims=True)
            weights = gamma.sum(axis=0)
            self.means = (gamma.T @ values) / weights[:, None]
            for state in range(2):
                centered = values - self.means[state]
                self.variances[state] = np.maximum(
                    (gamma[:, state, None] * centered**2).sum(axis=0) / weights[state],
                    HMM_VARIANCE_FLOOR,
                )
            if log_likelihood - previous < HMM_TOLERANCE:
                break
            previous = log_likelihood
        order, self.labels = _state_labels(self.means)
        self.means = self.means[order]
        self.variances = self.variances[order]
        self.transition = self.transition[np.ix_(order, order)]
        self.initial = self.initial[order]
        return self

    def _forward(self, log_b: np.ndarray) -> tuple[np.ndarray, float]:
        log_transition = np.log(self.transition)
        log_alpha = np.empty_like(log_b)
        log_alpha[0] = np.log(self.initial) + log_b[0]
        for index in range(1, len(log_b)):
            log_alpha[index] = log_b[index] + _logsumexp(
                log_alpha[index - 1][:, None] + log_transition, axis=0
            )
        return log_alpha, float(_logsumexp(log_alpha[-1], axis=0))

    def _backward(self, log_b: np.ndarray) -> np.ndarray:
        log_transition = np.log(self.transition)
        log_beta = np.zeros_like(log_b)
        for index in range(len(log_b) - 2, -1, -1):
            log_beta[index] = _logsumexp(
                log_transition + (log_b[index + 1] + log_beta[index + 1])[None, :], axis=1
            )
        return log_beta

    def predict(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        log_alpha, _ = self._forward(self._log_emissions(values))
        log_alpha -= _logsumexp(log_alpha, axis=1)[:, None]
        probabilities = np.exp(log_alpha)
        return np.argmax(probabilities, axis=1), probabilities

    def params(self) -> dict[str, object]:
        return {
            "means": self.means.tolist(),
            "variances": self.variances.tolist(),
            "transition": self.transition.tolist(),
            "initial": self.initial.tolist(),
        }

    @classmethod
    def from_params(cls, params: dict[str, object]) -> "CausalGaussianHmm":
        model = cls()
        model.means = _matrix(params.get("means"), 2, FEATURE_COUNT)
        model.variances = np.maximum(_matrix(params.get("variances"), 2, FEATURE_COUNT), HMM_VARIANCE_FLOOR)
        model.transition = _matrix(params.get("transition"), 2, 2)
        model.initial = _vector(params.get("initial"), 2)
        if (model.transition <= 0).any() or (model.initial <= 0).any():
            raise RegimeError("stored HMM probabilities are not positive")
        return model


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    peak = np.max(values, axis=axis, keepdims=True)
    return np.squeeze(peak, axis=axis) + np.log(np.sum(np.exp(values - peak), axis=axis))


class StatisticalJumpModel:
    def __init__(self, state_count: int = 2, jump_penalty: float = 10.0) -> None:
        if state_count not in (2, 3):
            raise RegimeError("the jump model supports two or three states")
        self.state_count = state_count
        self.name = METHOD_JUMP if state_count == 2 else METHOD_JUMP_K3
        self.jump_penalty: float | None = float(jump_penalty)
        self.centers = np.zeros((state_count, FEATURE_COUNT))
        self.labels: tuple[str, ...] = (
            (LABEL_CALM, LABEL_STRESS) if state_count == 2 else (LABEL_CALM, LABEL_BULL, LABEL_STRESS)
        )

    @property
    def penalty(self) -> float:
        return 0.0 if self.jump_penalty is None else self.jump_penalty

    def _objective(self, values: np.ndarray, centers: np.ndarray, states: np.ndarray) -> float:
        fit = 0.5 * np.sum((values - centers[states]) ** 2)
        return float(fit + self.penalty * np.count_nonzero(np.diff(states)))

    def fit(self, values: np.ndarray, seed: int = RANDOM_SEED) -> "StatisticalJumpModel":
        rng = np.random.default_rng(seed)
        best: tuple[float, np.ndarray] | None = None
        for _ in range(JUMP_STARTS):
            centers = _kmeans_plus_plus(values, self.state_count, rng)
            states = np.full(len(values), -1)
            for _ in range(JUMP_MAX_ITERATIONS):
                updated = _viterbi(_squared_distances(values, centers), self.penalty)
                if np.array_equal(updated, states):
                    break
                states = updated
                for state in range(self.state_count):
                    members = values[states == state]
                    if len(members):
                        centers[state] = members.mean(axis=0)
            objective = self._objective(values, centers, states)
            if best is None or objective < best[0]:
                best = (objective, centers.copy())
        if best is None:
            raise RegimeError("the jump model did not fit")
        order, self.labels = _state_labels(best[1])
        self.centers = best[1][order]
        return self

    def predict(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        costs = _squared_distances(values, self.centers)
        jumps = _transition_cost(self.state_count, self.penalty)
        states = np.empty(len(values), dtype=int)
        probabilities = np.empty((len(values), self.state_count))
        value = costs[0] - costs[0].min()
        for index in range(len(values)):
            if index:
                value = costs[index] + np.min(value[None, :] + jumps, axis=1)
                value -= value.min()
            weights = np.exp(-value)
            probabilities[index] = weights / weights.sum()
            states[index] = int(np.argmin(value))
        return states, probabilities

    def params(self) -> dict[str, object]:
        return {"centers": self.centers.tolist()}

    @classmethod
    def from_params(cls, params: dict[str, object], state_count: int, jump_penalty: float) -> "StatisticalJumpModel":
        model = cls(state_count, jump_penalty)
        model.centers = _matrix(params.get("centers"), state_count, FEATURE_COUNT)
        return model


RegimeModel = VolThresholdRegime | CausalGaussianHmm | StatisticalJumpModel


def _new_model(method: str, jump_penalty: float | None = None) -> RegimeModel:
    if method == METHOD_THRESHOLD:
        return VolThresholdRegime()
    if method == METHOD_HMM:
        return CausalGaussianHmm()
    if method in (METHOD_JUMP, METHOD_JUMP_K3):
        return StatisticalJumpModel(2 if method == METHOD_JUMP else 3, jump_penalty or JUMP_PENALTY_GRID[0])
    raise RegimeError(f"unknown regime method {method!r}")


def _stress_mask(model: RegimeModel, states: np.ndarray) -> np.ndarray:
    return states == model.labels.index(LABEL_STRESS)


def _transitions_per_year(states: np.ndarray) -> float:
    return float(np.count_nonzero(np.diff(states)) * DAYS_PER_YEAR / max(len(states), 1))


def _median_duration(states: np.ndarray) -> float:
    if not len(states):
        return 0.0
    boundaries = np.flatnonzero(np.diff(states)) + 1
    lengths = np.diff(np.concatenate(([0], boundaries, [len(states)])))
    return float(np.median(lengths))


def _separation(realized: np.ndarray, stress: np.ndarray) -> tuple[float | None, float]:
    if stress.all() or not stress.any():
        return None, 1.0
    stressed, calm = realized[stress], realized[~stress]
    ratio = float(np.mean(stressed) / np.mean(calm))
    p_value = float(mannwhitneyu(stressed, calm, alternative="greater").pvalue)
    return ratio, p_value


def _slice_metrics(model: RegimeModel, states: np.ndarray, realized: np.ndarray) -> dict[str, object]:
    stress = _stress_mask(model, states)
    ratio, p_value = _separation(realized, stress)
    return {
        "transitions_per_year": _transitions_per_year(states),
        "median_state_days": _median_duration(states),
        "stress_share": float(stress.mean()) if len(stress) else 0.0,
        "rv_ratio_stress_calm": ratio,
        "rv_mann_whitney_p": p_value,
    }


def tune_jump_penalty(
    features: RegimeFeatures, state_count: int, validation_start: int, test_start: int
) -> tuple[float, list[dict[str, object]]]:
    scaler = Standardizer.fit(features.values[:validation_start])
    standardized = scaler.apply(features.values[:test_start])
    realized = features.realized_variance[validation_start:test_start]
    trials: list[dict[str, object]] = []
    for penalty in JUMP_PENALTY_GRID:
        model = StatisticalJumpModel(state_count, penalty).fit(standardized[:validation_start])
        states, _ = model.predict(standardized)
        metrics = _slice_metrics(model, states[validation_start:], realized)
        trials.append({"jump_penalty": penalty, **metrics})

    def separation(trial: dict[str, object]) -> float:
        ratio = trial["rv_ratio_stress_calm"]
        return float(ratio) if isinstance(ratio, float) else 0.0

    def distance(trial: dict[str, object]) -> float:
        rate = float(trial["transitions_per_year"])
        return max(MIN_TRANSITIONS_PER_YEAR - rate, rate - MAX_TRANSITIONS_PER_YEAR, 0.0)

    chosen = min(trials, key=lambda trial: (distance(trial), -separation(trial)))
    return float(chosen["jump_penalty"]), trials


def _production_params(
    model: RegimeModel, scaler: Standardizer, last_day: date
) -> dict[str, object]:
    return {
        "state_count": model.state_count,
        "labels": list(model.labels),
        "jump_penalty": model.jump_penalty,
        "standardizer": scaler.params(),
        "model": model.params(),
        "fitted_through": last_day.isoformat(),
    }


def evaluate_regime_models(series: DailySeries) -> RegimeEvalResult:
    if len(series) < MIN_REGIME_DAYS:
        raise RegimeError(f"{series.asset}: regime evaluation needs {MIN_REGIME_DAYS} complete days")
    features = causal_regime_features(series)
    length = len(features.days)
    test_start = length - TEST_DAYS
    validation_start = test_start - VALIDATION_DAYS
    penalties: dict[str, float] = {}
    tuning: dict[str, list[dict[str, object]]] = {}
    for method, state_count in ((METHOD_JUMP, 2), (METHOD_JUMP_K3, 3)):
        penalties[method], tuning[method] = tune_jump_penalty(
            features, state_count, validation_start, test_start
        )
    test_scaler = Standardizer.fit(features.values[:test_start])
    standardized = test_scaler.apply(features.values)
    test_realized = features.realized_variance[test_start:]
    metrics: dict[str, dict[str, object]] = {}
    for method in METHODS:
        model = _new_model(method, penalties.get(method)).fit(standardized[:test_start])
        states, _ = model.predict(standardized)
        metrics[method] = {
            **_slice_metrics(model, states[test_start:], test_realized),
            "test_days": TEST_DAYS,
            "test_start": features.days[test_start].isoformat(),
        }
        if method in tuning:
            metrics[method]["jump_penalty_trials"] = tuning[method]
    champion = _choose_champion(metrics)
    full_scaler = Standardizer.fit(features.values)
    full = full_scaler.apply(features.values)
    production = {
        method: _production_params(
            _new_model(method, penalties.get(method)).fit(full), full_scaler, features.days[-1]
        )
        for method in METHODS
    }
    return RegimeEvalResult(
        champion,
        penalties,
        metrics,
        production,
        series.snapshot_hash(),
        TEST_DAYS,
    )


def _significant(metrics: dict[str, object]) -> bool:
    p_value = metrics.get("rv_mann_whitney_p")
    return isinstance(p_value, float) and p_value < SIGNIFICANCE


def _choose_champion(metrics: dict[str, dict[str, object]]) -> str:
    jump, hmm = metrics[METHOD_JUMP], metrics[METHOD_HMM]
    calmer = float(jump["transitions_per_year"]) < float(hmm["transitions_per_year"])
    if calmer and _significant(jump):
        return METHOD_JUMP
    if _significant(hmm):
        return METHOD_HMM
    return METHOD_THRESHOLD


def regime_model_runs(result: RegimeEvalResult, commit: str) -> list[ModelRunRecord]:
    return [
        ModelRunRecord(
            task=REGIME_TASK,
            model=method,
            asset=REGIME_ASSET,
            horizon_days=1,
            params={"method": method, **result.production_params[method]},
            data_snapshot=result.data_snapshot,
            git_commit=commit,
            metrics=_json_ready(result.model_metrics[method]),
            champion=method == result.champion,
        )
        for method in METHODS
    ]


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, bool | int | str) or value is None:
        return value
    if isinstance(value, float | np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return str(value)


def model_from_params(params: dict[str, object]) -> tuple[RegimeModel, Standardizer]:
    method = params.get("method")
    if not isinstance(method, str):
        raise RegimeError("stored regime method is missing")
    inner = params.get("model")
    scaler_params = params.get("standardizer")
    if not isinstance(inner, dict) or not isinstance(scaler_params, dict):
        raise RegimeError("stored regime parameters are malformed")
    scaler = Standardizer.from_params(scaler_params)
    if method == METHOD_THRESHOLD:
        return VolThresholdRegime.from_params(inner), scaler
    if method == METHOD_HMM:
        return CausalGaussianHmm.from_params(inner), scaler
    if method in (METHOD_JUMP, METHOD_JUMP_K3):
        penalty = params.get("jump_penalty")
        if not is_real_number(penalty) or penalty < 0:
            raise RegimeError("stored jump penalty is malformed")
        return (
            StatisticalJumpModel.from_params(inner, 2 if method == METHOD_JUMP else 3, float(penalty)),
            scaler,
        )
    raise RegimeError(f"unknown regime method {method!r}")


def regime_snapshot(
    series: DailySeries,
    params: dict[str, object],
    as_of_date: date,
    model_run_id: object,
) -> RegimeSnapshotDraft:
    model, scaler = model_from_params(params)
    features = causal_regime_features(series)
    states, probabilities = model.predict(scaler.apply(features.values))
    last = probabilities[-1]
    if not np.isfinite(last).all():
        raise RegimeError("regime probabilities are not finite")
    state_probs = {label: round(float(last[index]), 12) for index, label in enumerate(model.labels)}
    stress_prob = min(max(state_probs[LABEL_STRESS], 0.0), 1.0)
    return RegimeSnapshotDraft(
        as_of_date=as_of_date,
        asset=series.asset,
        model_run_id=model_run_id,
        method=model.name,
        state_count=model.state_count,
        state_label=model.labels[int(states[-1])],
        stress_prob=stress_prob,
        state_probs=state_probs,
        jump_penalty=model.jump_penalty,
    )


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    try:
        store = PostgresHistoryStore.connect(os.environ.get("ML_DATABASE_URL", ""))
    except HistoryStoreError as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    try:
        asset = validate_asset(arguments.asset)
        series = daily_series(asset, store.hourly_closes(asset))
        result = evaluate_regime_models(series)
        if arguments.save:
            store.insert_model_runs(regime_model_runs(result, git_commit()))
    except (RegimeError, HistoryError, HistoryStoreError) as error:
        logger.error("%s", error)
        return EXIT_FAILED
    finally:
        store.close()
    logger.info("regime champion=%s jump_penalties=%s", result.champion, result.jump_penalties)
    for method, metrics in result.model_metrics.items():
        logger.info(
            "%s %s",
            method,
            {key: value for key, value in metrics.items() if key != "jump_penalty_trials"},
        )
    return EXIT_OK


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ml-worker-regime",
        description="Walk-forward comparison of volatility threshold, Gaussian HMM and jump model regimes.",
    )
    parser.add_argument("--asset", default=REGIME_ASSET)
    parser.add_argument("--save", action="store_true", help="store the result in model_runs")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
