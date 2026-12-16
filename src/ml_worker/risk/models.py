import warnings
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries

EWMA_LAMBDA = 0.94
EWMA_WARMUP_DAYS = 30
HAR_WEEK_DAYS = 7
HAR_MONTH_DAYS = 30
GARCH_SCALE = 100.0
GARCH_REFIT_EVERY = 5
GARCH_MAX_TRAIN_DAYS = 1500
BOOSTING_REFIT_EVERY = 30
BOOSTING_VALIDATION_FRACTION = 0.2
BOOSTING_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "n_estimators": 600,
    "num_leaves": 15,
    "max_depth": 4,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "verbose": -1,
}
BOOSTING_EARLY_STOPPING_ROUNDS = 50


class ModelError(RuntimeError):
    pass


class VolatilityModel(Protocol):
    name: str
    complexity: int

    def params(self) -> dict[str, object]: ...

    def forecast(self, history: DailySeries, horizon: int) -> float: ...


def _floor(value: float) -> float:
    if not np.isfinite(value):
        raise ModelError("forecast is not finite")
    return max(float(value), VARIANCE_FLOOR)


@dataclass
class EwmaModel:
    name: str = "ewma"
    complexity: int = 0
    decay: float = EWMA_LAMBDA

    def params(self) -> dict[str, object]:
        return {"lambda": self.decay, "warmup_days": EWMA_WARMUP_DAYS}

    def forecast(self, history: DailySeries, horizon: int) -> float:
        returns = history.returns
        if len(returns) <= EWMA_WARMUP_DAYS:
            raise ModelError("not enough history for EWMA")
        variance = float(np.mean(returns[:EWMA_WARMUP_DAYS] ** 2))
        for value in returns[EWMA_WARMUP_DAYS:]:
            variance = self.decay * variance + (1.0 - self.decay) * value * value
        return _floor(horizon * variance)


@dataclass
class GarchModel:
    name: str = "garch11_t"
    complexity: int = 1
    _fitted_at: int = field(default=-GARCH_REFIT_EVERY, repr=False)
    _params: np.ndarray | None = field(default=None, repr=False)

    def params(self) -> dict[str, object]:
        return {
            "p": 1,
            "q": 1,
            "distribution": "studentst",
            "mean": "zero",
            "refit_every_days": GARCH_REFIT_EVERY,
            "max_train_days": GARCH_MAX_TRAIN_DAYS,
        }

    def forecast(self, history: DailySeries, horizon: int) -> float:
        from arch import arch_model

        returns = history.returns[-GARCH_MAX_TRAIN_DAYS:] * GARCH_SCALE
        if len(returns) < 250:
            raise ModelError("not enough history for GARCH")
        model = arch_model(returns, mean="Zero", vol="GARCH", p=1, q=1, dist="t")
        if (
            self._params is None
            or len(history) < self._fitted_at
            or len(history) - self._fitted_at >= GARCH_REFIT_EVERY
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted = model.fit(disp="off", show_warning=False)
            if fitted.convergence_flag != 0:
                raise ModelError("GARCH did not converge")
            self._params = np.asarray(fitted.params)
            self._fitted_at = len(history)
        fixed = model.fix(self._params)
        variance = fixed.forecast(horizon=horizon, reindex=False).variance
        return _floor(float(np.sum(variance.to_numpy()[-1])) / GARCH_SCALE**2)


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    sums = np.cumsum(np.insert(values, 0, 0.0))
    result = np.full(len(values), np.nan)
    result[window - 1 :] = (sums[window:] - sums[:-window]) / window
    return result


def har_features(history: DailySeries) -> np.ndarray:
    realized = history.realized_variance
    return np.column_stack(
        [
            realized,
            _rolling_mean(realized, HAR_WEEK_DAYS),
            _rolling_mean(realized, HAR_MONTH_DAYS),
        ]
    )


def direct_targets(history: DailySeries, horizon: int) -> np.ndarray:
    realized = history.realized_variance
    targets = np.full(len(realized), np.nan)
    sums = np.cumsum(np.insert(realized, 0, 0.0))
    last = len(realized) - horizon
    if last > 0:
        targets[:last] = sums[1 + horizon : 1 + horizon + last] - sums[1 : 1 + last]
    return targets


@dataclass
class HarModel:
    name: str = "har_rv"
    complexity: int = 2

    def params(self) -> dict[str, object]:
        return {"week_days": HAR_WEEK_DAYS, "month_days": HAR_MONTH_DAYS, "fit": "ols"}

    def forecast(self, history: DailySeries, horizon: int) -> float:
        features = har_features(history)
        targets = direct_targets(history, horizon)
        rows = np.isfinite(features).all(axis=1) & np.isfinite(targets)
        if rows.sum() < 250:
            raise ModelError("not enough history for HAR")
        design = np.column_stack([np.ones(rows.sum()), features[rows]])
        coefficients, *_ = np.linalg.lstsq(design, targets[rows], rcond=None)
        latest = features[-1]
        if not np.isfinite(latest).all():
            raise ModelError("latest HAR features are incomplete")
        return _floor(float(coefficients[0] + latest @ coefficients[1:]))


def boosting_features(history: DailySeries) -> np.ndarray:
    har = har_features(history)
    returns = history.returns
    return np.column_stack(
        [
            np.log(har),
            np.log(history.range_variance),
            np.log(_rolling_mean(history.range_variance, HAR_WEEK_DAYS)),
            returns,
            np.abs(returns),
            _rolling_mean(returns, HAR_WEEK_DAYS),
        ]
    )


@dataclass
class BoostingModel:
    name: str = "lightgbm_har"
    complexity: int = 3
    _fitted_at: int = field(default=-BOOSTING_REFIT_EVERY, repr=False)
    _models: dict[int, object] = field(default_factory=dict, repr=False)

    def params(self) -> dict[str, object]:
        return {
            **BOOSTING_PARAMS,
            "target": "log_sum_rv",
            "early_stopping_rounds": BOOSTING_EARLY_STOPPING_ROUNDS,
            "validation_fraction": BOOSTING_VALIDATION_FRACTION,
            "refit_every_days": BOOSTING_REFIT_EVERY,
        }

    def forecast(self, history: DailySeries, horizon: int) -> float:
        features = boosting_features(history)
        latest = features[-1]
        if not np.isfinite(latest).all():
            raise ModelError("latest boosting features are incomplete")
        stale = (
            len(history) < self._fitted_at
            or len(history) - self._fitted_at >= BOOSTING_REFIT_EVERY
        )
        if stale:
            self._models.clear()
        if horizon not in self._models:
            self._models[horizon] = self._fit(features, direct_targets(history, horizon))
            self._fitted_at = len(history)
        predictor = self._models[horizon]
        prediction = predictor.predict(latest.reshape(1, -1))[0]
        return _floor(float(np.exp(prediction)))

    def _fit(self, features: np.ndarray, targets: np.ndarray) -> object:
        import lightgbm

        rows = np.isfinite(features).all(axis=1) & np.isfinite(targets) & (targets > 0)
        inputs, outputs = features[rows], np.log(targets[rows])
        if len(outputs) < 500:
            raise ModelError("not enough history for LightGBM")
        split = int(len(outputs) * (1.0 - BOOSTING_VALIDATION_FRACTION))
        model = lightgbm.LGBMRegressor(**BOOSTING_PARAMS, random_state=7, n_jobs=2)
        model.fit(
            inputs[:split],
            outputs[:split],
            eval_X=(inputs[split:],),
            eval_y=(outputs[split:],),
            callbacks=[
                lightgbm.early_stopping(BOOSTING_EARLY_STOPPING_ROUNDS, verbose=False)
            ],
        )
        return model


def candidate_models() -> list[VolatilityModel]:
    return [EwmaModel(), GarchModel(), HarModel(), BoostingModel()]
