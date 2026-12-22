import gc
import logging
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Protocol

import numpy as np

from ml_worker.risk.evaluation import TEST_DAYS, ForecastPath
from ml_worker.risk.models import ModelError
from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries, future_sum

CHRONOS3_TINY_MODEL = "chronos3_tiny_zs"
CHRONOS3_TINY_REPO = "amazon/chronos-3-tiny"
CHRONOS3_TINY_REVISION = "54f1ce6f9b179e4d276c025ba91ccb17c93df235"
CHRONOS3_TINY_LICENSE = "Apache-2.0"
CHRONOS3_TINY_CUTOFF_DAY = date(2025, 1, 15)
CHRONOS3_TINY_COMPLEXITY = 4
CONTAMINATION_MARGIN = timedelta(days=30)
CONTEXT_LENGTH = 512
PREDICTION_STEPS = 7
BATCH_SIZE = 16
CALL_ROWS = 64
MIN_CONTEXT_DAYS = 64
SMEARING_WINDOW = 250
SMEARING_MIN_COUNT = 60
SMEARING_CLIP = 4.0
MAX_LOG_VALUE = 700.0
MIN_THREADS = 1
MAX_THREADS = 16
DEFAULT_THREADS = 4
REVISION_PATTERN = re.compile(r"[0-9a-f]{40}")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
TRUE_VALUES = frozenset({"true", "1", "yes"})
FALSE_VALUES = frozenset({"false", "0", "no"})
LOAD_FAILURES: tuple[type[Exception], ...] = (Exception,)

logger = logging.getLogger("ml_worker.risk")


class ChronosPredictor(Protocol):
    def predict_log_rv_medians(self, contexts: Sequence[np.ndarray]) -> np.ndarray: ...

    def close(self) -> None: ...


ChronosLoader = Callable[[], ChronosPredictor]


@dataclass(frozen=True)
class FoundationSettings:
    enabled: bool = True
    offline: bool = False
    threads: int = DEFAULT_THREADS
    revision: str = CHRONOS3_TINY_REVISION

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool) or not isinstance(self.offline, bool):
            raise ModelError("Chronos enabled and offline settings must be booleans")
        if (
            isinstance(self.threads, bool)
            or not isinstance(self.threads, int)
            or not MIN_THREADS <= self.threads <= MAX_THREADS
        ):
            raise ModelError(
                f"Chronos threads must be an integer from {MIN_THREADS} to {MAX_THREADS}"
            )
        validate_revision(self.revision)

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str] | None = None
    ) -> "FoundationSettings":
        source = os.environ if environment is None else environment
        threads_text = source.get("ML_CHRONOS_THREADS", str(DEFAULT_THREADS)).strip()
        if not (threads_text.isascii() and threads_text.isdigit()):
            raise ModelError(
                f"ML_CHRONOS_THREADS must be an integer from {MIN_THREADS} to {MAX_THREADS}"
            )
        revision = source.get("ML_CHRONOS_REVISION", CHRONOS3_TINY_REVISION).strip()
        return cls(
            enabled=_flag(source, "ML_CHRONOS_ENABLED", True),
            offline=_flag(source, "ML_CHRONOS_OFFLINE", False),
            threads=int(threads_text),
            revision=revision,
        )


def validate_revision(revision: object) -> str:
    if not isinstance(revision, str) or not REVISION_PATTERN.fullmatch(revision):
        raise ModelError(
            "Chronos revision must be a 40-character lowercase commit hash"
        )
    return revision


def _flag(source: Mapping[str, str], name: str, default: bool) -> bool:
    raw = source.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in TRUE_VALUES:
        return True
    if value in FALSE_VALUES:
        return False
    raise ModelError(f"{name} must be true or false")


class Chronos3TinyPredictor:
    def __init__(self, settings: FoundationSettings) -> None:
        for name in THREAD_VARIABLES:
            os.environ[name] = str(settings.threads)
        if settings.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            import torch
            from chronos import BaseChronosPipeline
        except ImportError:
            raise ModelError(
                f"{CHRONOS3_TINY_MODEL} runtime is not installed"
            ) from None
        torch.set_num_threads(settings.threads)
        self._torch = torch
        self._pipeline = self._load(BaseChronosPipeline, settings)

    @staticmethod
    def _load(pipeline_class: object, settings: FoundationSettings) -> object:
        options = {"revision": settings.revision, "device_map": "cpu"}
        try:
            return pipeline_class.from_pretrained(
                CHRONOS3_TINY_REPO, local_files_only=True, **options
            )
        except LOAD_FAILURES as error:
            if settings.offline:
                raise ModelError(
                    f"{CHRONOS3_TINY_MODEL} weights are not usable from the local "
                    f"cache: {type(error).__name__}"
                ) from None
        try:
            return pipeline_class.from_pretrained(
                CHRONOS3_TINY_REPO, local_files_only=False, **options
            )
        except LOAD_FAILURES as error:
            raise ModelError(
                f"{CHRONOS3_TINY_MODEL} weights could not be downloaded: "
                f"{type(error).__name__}"
            ) from None

    def predict_log_rv_medians(self, contexts: Sequence[np.ndarray]) -> np.ndarray:
        if self._pipeline is None:
            raise ModelError(f"{CHRONOS3_TINY_MODEL} predictor is closed")
        rows: list[np.ndarray] = []
        for start in range(0, len(contexts), CALL_ROWS):
            chunk = [
                self._torch.tensor(np.asarray(context, dtype=np.float32))
                for context in contexts[start : start + CALL_ROWS]
            ]
            _, medians = self._pipeline.predict_quantiles(
                chunk,
                prediction_length=PREDICTION_STEPS,
                quantile_levels=[0.5],
                batch_size=BATCH_SIZE,
                cross_learning=False,
            )
            rows.extend(
                np.asarray(median.double().numpy()).reshape(-1)[:PREDICTION_STEPS]
                for median in medians
            )
        return np.stack(rows) if rows else np.empty((0, PREDICTION_STEPS))

    def close(self) -> None:
        self._pipeline = None
        gc.collect()


class CachedChronosLoader:
    def __init__(self, factory: Callable[[], ChronosPredictor]) -> None:
        self._factory = factory
        self._predictor: ChronosPredictor | None = None
        self._error: ModelError | None = None

    def __call__(self) -> ChronosPredictor:
        if self._predictor is not None:
            return self._predictor
        if self._error is not None:
            raise self._error
        try:
            self._predictor = self._factory()
        except ModelError as error:
            self._error = error
            raise
        except LOAD_FAILURES as error:
            self._error = ModelError(
                f"{CHRONOS3_TINY_MODEL} could not be loaded: {type(error).__name__}"
            )
            raise self._error from None
        return self._predictor

    @property
    def loaded(self) -> bool:
        return self._predictor is not None

    def close(self) -> None:
        if self._predictor is not None:
            self._predictor.close()
            self._predictor = None
        gc.collect()


def chronos_loader_from_settings(
    settings: FoundationSettings,
) -> CachedChronosLoader | None:
    if not settings.enabled:
        return None
    return CachedChronosLoader(lambda: Chronos3TinyPredictor(settings))


@dataclass(frozen=True)
class ChronosForecastPath(ForecastPath):
    live_variance: float | None = None


@dataclass(frozen=True)
class ChronosSweep:
    paths: dict[int, ChronosForecastPath]
    smearing_factors: tuple[float, ...]


def chronos_eligible(series: DailySeries) -> bool:
    total = len(series)
    if total < TEST_DAYS + PREDICTION_STEPS:
        return False
    first_test_day = series.days[total - TEST_DAYS - PREDICTION_STEPS + 1]
    return first_test_day > CHRONOS3_TINY_CUTOFF_DAY + CONTAMINATION_MARGIN


def sweep_start(total_days: int) -> int:
    first_test_origin = total_days - TEST_DAYS - PREDICTION_STEPS + 1
    return max(
        MIN_CONTEXT_DAYS, first_test_origin - SMEARING_WINDOW - (PREDICTION_STEPS - 1)
    )


def duan_smearing(
    log_targets: np.ndarray, origins: np.ndarray, predictions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(origins)
    start = int(origins[0])
    residuals = np.full((count, PREDICTION_STEPS), np.nan)
    for step in range(1, PREDICTION_STEPS + 1):
        target_index = origins + step - 1
        inside = target_index < len(log_targets)
        residuals[inside, step - 1] = (
            log_targets[target_index[inside]] - predictions[inside, step - 1]
        )
    factors = np.ones((count, PREDICTION_STEPS))
    variances = np.full((count, PREDICTION_STEPS), np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        for row, origin in enumerate(origins):
            for step in range(1, PREDICTION_STEPS + 1):
                low = max(start, int(origin) - step - SMEARING_WINDOW + 1)
                high = int(origin) - step
                if high >= low:
                    block = residuals[low - start : high - start + 1, step - 1]
                    block = block[np.isfinite(block)]
                    if len(block) >= SMEARING_MIN_COUNT:
                        factors[row, step - 1] = float(
                            np.mean(
                                np.exp(np.clip(block, -SMEARING_CLIP, SMEARING_CLIP))
                            )
                        )
                value = float(predictions[row, step - 1])
                if not math.isfinite(value) or value >= MAX_LOG_VALUE:
                    continue
                scaled = math.exp(value) * factors[row, step - 1]
                if math.isfinite(scaled):
                    variances[row, step - 1] = max(
                        scaled - VARIANCE_FLOOR, VARIANCE_FLOOR
                    )
    return variances, factors, residuals


def _path(
    series: DailySeries,
    horizon: int,
    origins: np.ndarray,
    variances: np.ndarray,
    live_variance: float | None,
) -> ChronosForecastPath:
    total = len(series)
    position = {int(origin): index for index, origin in enumerate(origins)}
    kept_origins: list[int] = []
    kept_forecasts: list[float] = []
    realized: list[float] = []
    failed = 0
    for origin in range(total - TEST_DAYS - horizon + 1, total - horizon + 1):
        index = position.get(origin)
        steps = None if index is None else variances[index, :horizon]
        total_variance = (
            float(np.sum(steps))
            if steps is not None and np.isfinite(steps).all()
            else math.nan
        )
        if not math.isfinite(total_variance) or total_variance <= 0:
            failed += 1
            continue
        kept_origins.append(origin)
        kept_forecasts.append(total_variance)
        realized.append(future_sum(series.realized_variance, origin, horizon))
    return ChronosForecastPath(
        CHRONOS3_TINY_MODEL,
        CHRONOS3_TINY_COMPLEXITY,
        horizon,
        np.array(kept_origins, dtype=int),
        np.array(kept_forecasts),
        np.array(realized),
        failed,
        live_variance,
    )


def chronos3_walk_forward(
    series: DailySeries, predictor: ChronosPredictor
) -> ChronosSweep:
    total = len(series)
    targets = np.log(np.asarray(series.realized_variance, dtype=float) + VARIANCE_FLOOR)
    origins = np.arange(sweep_start(total), total + 1)
    contexts = [
        targets[max(0, int(origin) - CONTEXT_LENGTH) : int(origin)]
        for origin in origins
    ]
    predictions = np.asarray(predictor.predict_log_rv_medians(contexts), dtype=float)
    if predictions.shape != (len(origins), PREDICTION_STEPS):
        raise ModelError(
            f"{CHRONOS3_TINY_MODEL} returned predictions of shape {predictions.shape}"
        )
    variances, factors, _ = duan_smearing(targets, origins, predictions)
    live_steps = variances[-1]
    paths = {}
    for horizon in (1, PREDICTION_STEPS):
        live = float(np.sum(live_steps[:horizon]))
        live_value = live if math.isfinite(live) and live > 0 else None
        paths[horizon] = _path(series, horizon, origins, variances, live_value)
    return ChronosSweep(paths, tuple(float(value) for value in factors[-1]))


def chronos_params(
    revision: str, smearing_factors: Sequence[float], fallback_model: str
) -> dict[str, object]:
    return {
        "hf_repo": CHRONOS3_TINY_REPO,
        "hf_revision": revision,
        "license": CHRONOS3_TINY_LICENSE,
        "cutoff_date": CHRONOS3_TINY_CUTOFF_DAY.isoformat(),
        "context_length": CONTEXT_LENGTH,
        "input_transform": "log_rv",
        "smearing_window": SMEARING_WINDOW,
        "smearing_min_count": SMEARING_MIN_COUNT,
        "smearing_clip": SMEARING_CLIP,
        "smearing_factors": [round(float(value), 12) for value in smearing_factors],
        "fallback_model": fallback_model,
        "selection": "daily",
        "chronos_evaluated": True,
        "chronos_revision": revision,
    }
