import logging
import time
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import numpy as np

from fm_eval import FmEvalError
from fm_eval.adapters import (
    FoundationAdapter,
    SeriesInput,
    daily_stamps,
    origin_seed,
)
from fm_eval.data import (
    AssetDataset,
    asset_file,
    load_arrays,
)
from fm_eval.registry import ModelSpec
from fm_eval.transforms import (
    EPSILON,
    STEPS,
    HorizonPath,
    backtest_direct_quantile_var,
    context_window,
    duan_smearing_variances,
    ensemble_path,
    horizon_paths,
    kronos_path_variances,
    log_realized_variance,
    quantile_integral_variance,
    quantile_variance_trapezoid,
    sorted_quantiles,
    sweep_start,
    test_origins,
    union_test_origins,
)
from ml_worker.risk.evaluate import backtest_champion_var
from ml_worker.risk.evaluation import (
    HORIZONS,
    EvaluationError,
    score_paths,
    walk_forward,
)
from ml_worker.risk.models import candidate_models
from ml_worker.risk.var import LEVELS, VarError, backtest_var

PATHS_DIRECTORY = "paths"
CLASSICAL_DIRECTORY = "classical"
RSS_LIMIT_BYTES = int(4.5 * 1024**3)
ORIGIN_CHUNK = 64

logger = logging.getLogger("fm_eval")


class ResourceLimitError(FmEvalError):
    pass


def current_rss() -> int:
    try:
        import psutil
    except ImportError:
        return 0
    return int(psutil.Process().memory_info().rss)


def _check_limits(deadline: float | None) -> int:
    rss = current_rss()
    if rss > RSS_LIMIT_BYTES:
        raise ResourceLimitError(
            f"process RSS {rss / 1024**3:.2f} GB exceeds the 4.5 GB limit"
        )
    if deadline is not None and time.perf_counter() > deadline:
        raise ResourceLimitError("model time budget exceeded")
    return rss


def _path_arrays(prefix: str, path: HorizonPath) -> dict[str, np.ndarray]:
    return {
        f"{prefix}_origins": np.asarray(path.origins, dtype=np.int64),
        f"{prefix}_forecasts": np.asarray(path.forecasts, dtype=float),
        f"{prefix}_failed": np.array(path.failed, dtype=np.int64),
    }


def _fhs_arrays(
    prefix: str, returns: np.ndarray, path: HorizonPath
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    if len(path.origins) < 2:
        return arrays
    for level in LEVELS:
        tag = f"{prefix}{round(level * 100)}"
        try:
            backtest = backtest_var(returns, path.origins, path.forecasts, level)
        except VarError as error:
            logger.warning("%s VaR %s skipped: %s", prefix, tag, error)
            continue
        arrays[f"{tag}_origins"] = np.asarray(path.origins, dtype=np.int64)
        arrays[f"{tag}_var"] = np.array(
            [item.value_at_risk for item in backtest.estimates]
        )
        arrays[f"{tag}_es"] = np.array(
            [item.expected_shortfall for item in backtest.estimates]
        )
        arrays[f"{tag}_violations"] = np.asarray(backtest.violations, dtype=bool)
    return arrays


def classical_arrays(dataset: AssetDataset) -> dict[str, np.ndarray]:
    series = dataset.series
    arrays: dict[str, np.ndarray] = {}
    champion_path_one_day = None
    for horizon in HORIZONS:
        paths = []
        for model in candidate_models():
            try:
                paths.append(walk_forward(model, series, horizon))
            except EvaluationError as error:
                logger.warning(
                    "%s %s h=%d: %s", series.asset, model.name, horizon, error
                )
        result = score_paths(paths)
        arrays[f"champion_h{horizon}"] = np.array(result.champion)
        for path in paths:
            prefix = f"{path.model}_h{horizon}"
            arrays[f"{prefix}_origins"] = np.asarray(path.origins, dtype=np.int64)
            arrays[f"{prefix}_forecasts"] = np.asarray(path.forecasts, dtype=float)
            arrays[f"{prefix}_failed"] = np.array(path.failed, dtype=np.int64)
            if horizon == 1 and path.model == result.champion:
                champion_path_one_day = path
    arrays["models"] = np.array([model.name for model in candidate_models()])
    if champion_path_one_day is not None:
        for backtest in backtest_champion_var(series, champion_path_one_day):
            tag = f"fhs{round(backtest.level * 100)}"
            arrays[f"{tag}_origins"] = np.asarray(
                champion_path_one_day.origins, dtype=np.int64
            )
            arrays[f"{tag}_var"] = np.array(
                [item.value_at_risk for item in backtest.estimates]
            )
            arrays[f"{tag}_es"] = np.array(
                [item.expected_shortfall for item in backtest.estimates]
            )
            arrays[f"{tag}_violations"] = np.asarray(backtest.violations, dtype=bool)
    return arrays


def _series_inputs(
    dataset: AssetDataset, origins: Sequence[int], spec: ModelSpec, target: np.ndarray
) -> list[SeriesInput]:
    series = dataset.series
    log_range = np.log(np.asarray(series.range_variance, dtype=float) + EPSILON)
    items = []
    for origin in origins:
        window = context_window(target, int(origin), spec.context_length)
        if spec.covariates:
            items.append(
                SeriesInput(
                    window,
                    context_window(series.returns, int(origin), spec.context_length),
                    context_window(log_range, int(origin), spec.context_length),
                )
            )
        else:
            items.append(SeriesInput(window))
    return items


def run_log_rv(
    adapter: FoundationAdapter,
    spec: ModelSpec,
    dataset: AssetDataset,
    deadline: float | None = None,
) -> dict[str, np.ndarray]:
    series = dataset.series
    total = len(series)
    targets = log_realized_variance(series.realized_variance)
    origins = np.arange(sweep_start(total), total)
    medians, quantile_rows, levels = [], [], None
    for start in range(0, len(origins), ORIGIN_CHUNK):
        chunk = origins[start : start + ORIGIN_CHUNK]
        prediction = adapter.predict_log_rv(
            _series_inputs(dataset, chunk, spec, targets)
        )
        medians.append(
            np.asarray(prediction.medians, dtype=float).reshape(len(chunk), STEPS)
        )
        if spec.quantile_diagnostic and prediction.quantiles is not None:
            quantile_rows.append(np.asarray(prediction.quantiles, dtype=float))
            levels = prediction.levels
        _check_limits(deadline)
    predicted = np.concatenate(medians, axis=0)
    smeared = duan_smearing_variances(targets, origins, predicted)
    one_day, seven_day = horizon_paths(
        origins, smeared.variances, smeared.failed, total
    )
    arrays = {
        "sweep_origins": origins,
        "log_predictions": predicted,
        "step_variances": smeared.variances,
        **_path_arrays("h1", one_day),
        **_path_arrays("h7", seven_day),
        **_fhs_arrays("fhs", series.returns, one_day),
    }
    if quantile_rows and levels is not None:
        integral = np.stack(
            [
                quantile_integral_variance(levels, row)
                for row in np.concatenate(quantile_rows, axis=0)
            ]
        )
        failed = ~np.isfinite(integral)
        diagnostic_one, diagnostic_seven = horizon_paths(
            origins, integral, failed, total
        )
        arrays.update(_path_arrays("qint_h1", diagnostic_one))
        arrays.update(_path_arrays("qint_h7", diagnostic_seven))
    return arrays


def run_return_quantiles(
    adapter: FoundationAdapter,
    spec: ModelSpec,
    dataset: AssetDataset,
    deadline: float | None = None,
) -> dict[str, np.ndarray]:
    series = dataset.series
    total = len(series)
    origins = union_test_origins(total)
    rows, levels = [], None
    for start in range(0, len(origins), ORIGIN_CHUNK):
        chunk = origins[start : start + ORIGIN_CHUNK]
        prediction = adapter.predict_return_quantiles(
            _series_inputs(dataset, chunk, spec, series.returns)
        )
        rows.append(np.asarray(prediction.quantiles, dtype=float))
        levels = np.asarray(prediction.levels, dtype=float)
        _check_limits(deadline)
    if levels is None:
        raise FmEvalError(f"{spec.name}: no quantiles were produced")
    quantiles = sorted_quantiles(np.concatenate(rows, axis=0))
    variances = np.full((len(origins), STEPS), np.nan)
    failed = np.zeros((len(origins), STEPS), dtype=bool)
    for index in range(len(origins)):
        values, broken = quantile_variance_trapezoid(levels, quantiles[index])
        variances[index] = values
        failed[index] = broken or not np.isfinite(values).all()
    one_day, seven_day = horizon_paths(origins, variances, failed, total)
    arrays = {
        "sweep_origins": origins,
        "levels": levels,
        "step_variances": variances,
        **_path_arrays("h1", one_day),
        **_path_arrays("h7", seven_day),
        **_fhs_arrays("fhs", series.returns, one_day),
    }
    position = {int(origin): index for index, origin in enumerate(origins)}
    direct_origins = [
        int(origin)
        for origin in test_origins(total, 1)
        if not failed[position[int(origin)], 0]
        and np.isfinite(quantiles[position[int(origin)], 0]).all()
    ]
    if len(direct_origins) >= 2:
        step_one = np.stack(
            [quantiles[position[origin], 0] for origin in direct_origins]
        )
        for level in LEVELS:
            tag = f"q{round(level * 100)}"
            backtest = backtest_direct_quantile_var(
                series.returns, np.array(direct_origins), levels, step_one, level
            )
            arrays[f"{tag}_origins"] = backtest.origins
            arrays[f"{tag}_var"] = backtest.value_at_risk
            arrays[f"{tag}_es"] = backtest.expected_shortfall
            arrays[f"{tag}_violations"] = backtest.violations
            arrays[f"{tag}_alphas"] = backtest.alphas
    return arrays


def run_ohlcv_paths(
    adapter: FoundationAdapter,
    spec: ModelSpec,
    dataset: AssetDataset,
    samples: int,
    base_seed: int,
    deadline: float | None = None,
) -> dict[str, np.ndarray]:
    series = dataset.series
    total = len(series)
    ordinals = np.array([day.toordinal() for day in series.days], dtype=np.int64)
    values = dataset.ohlcva.values
    origins = union_test_origins(total)
    path_variances = np.full((len(origins), STEPS), np.nan)
    parkinson = np.full((len(origins), STEPS), np.nan)
    failed = np.zeros((len(origins), STEPS), dtype=bool)
    valid_paths = np.zeros(len(origins), dtype=np.int64)
    for index, origin in enumerate(origins):
        low = max(0, int(origin) - spec.context_length)
        window = values[low : int(origin)]
        history = daily_stamps(ordinals[low : int(origin)])
        last_day = series.days[int(origin) - 1]
        future = daily_stamps(
            [
                (last_day + timedelta(days=step)).toordinal()
                for step in range(1, STEPS + 1)
            ]
        )
        prediction = adapter.sample_paths(
            window,
            history,
            future,
            samples,
            origin_seed(base_seed, dataset.asset, int(origin)),
        )
        result = kronos_path_variances(
            prediction.paths, float(values[int(origin) - 1, 3])
        )
        path_variances[index] = result.path_return
        parkinson[index] = result.parkinson
        failed[index] = result.failed
        valid_paths[index] = result.valid_paths
        _check_limits(deadline)
    one_day, seven_day = horizon_paths(origins, path_variances, failed, total)
    park_one, park_seven = horizon_paths(
        origins, parkinson, failed | ~np.isfinite(parkinson), total
    )
    return {
        "sweep_origins": origins,
        "step_variances": path_variances,
        "valid_paths": valid_paths,
        "samples": np.array(samples, dtype=np.int64),
        **_path_arrays("h1", one_day),
        **_path_arrays("h7", seven_day),
        **_path_arrays("park_h1", park_one),
        **_path_arrays("park_h7", park_seven),
        **_fhs_arrays("fhs", series.returns, one_day),
    }


def run_ensemble(
    spec: ModelSpec, dataset: AssetDataset, run_directory: Path
) -> dict[str, np.ndarray]:
    classical_name, foundation_name = spec.components
    classical = load_arrays(
        asset_file(run_directory / PATHS_DIRECTORY / CLASSICAL_DIRECTORY, dataset.asset)
    )
    foundation_path = asset_file(
        run_directory / PATHS_DIRECTORY / foundation_name, dataset.asset
    )
    if not foundation_path.is_file():
        raise FmEvalError(
            f"{spec.name}: component {foundation_name} has no checkpoint for {dataset.asset}"
        )
    foundation = load_arrays(foundation_path)
    total = len(dataset.series)
    arrays: dict[str, np.ndarray] = {}
    paths = {}
    for horizon in HORIZONS:
        key = f"{classical_name}_h{horizon}"
        if f"{key}_origins" not in classical:
            raise FmEvalError(
                f"{spec.name}: classical {classical_name} path is missing for {dataset.asset}"
            )
        paths[horizon] = ensemble_path(
            horizon,
            (classical[f"{key}_origins"], classical[f"{key}_forecasts"]),
            (foundation[f"h{horizon}_origins"], foundation[f"h{horizon}_forecasts"]),
            test_origins(total, horizon).tolist(),
        )
        arrays.update(_path_arrays(f"h{horizon}", paths[horizon]))
    arrays.update(_fhs_arrays("fhs", dataset.series.returns, paths[1]))
    return arrays
