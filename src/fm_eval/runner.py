import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fm_eval import FmEvalError
from fm_eval.adapters import (
    FoundationAdapter,
    load_adapter,
)
from fm_eval.benchmark import read_kronos_plan
from fm_eval.data import (
    AssetDataset,
    asset_file,
    read_json,
    save_arrays,
    write_json,
)
from fm_eval.pathways import (
    CLASSICAL_DIRECTORY,
    PATHS_DIRECTORY,
    RSS_LIMIT_BYTES,
    ResourceLimitError,
    classical_arrays,
    current_rss,
    run_ensemble,
    run_log_rv,
    run_ohlcv_paths,
    run_return_quantiles,
)
from fm_eval.registry import AdapterKind, ModelSpec, Pathway, verify_post_cutoff
from fm_eval.scoring import score_experiment
from fm_eval.transforms import (
    TEST_ORIGINS,
)
from ml_worker.risk.evaluation import (
    EvaluationError,
)
from ml_worker.risk.var import VarError

__all__ = [
    "CLASSICAL_DIRECTORY",
    "PATHS_DIRECTORY",
    "RSS_LIMIT_BYTES",
    "ResourceLimitError",
    "RunOptions",
    "classical_arrays",
    "current_rss",
    "run_ensemble",
    "run_log_rv",
    "run_ohlcv_paths",
    "run_return_quantiles",
    "run_walk_forward",
    "score_experiment",
]

RUN_STATUS_FILE = "run_status.json"
BENCHMARK_FILE = "benchmark_7d0.json"
BASE_SEED = 20261220
KRONOS_DEFAULT_SAMPLES = 30

logger = logging.getLogger("fm_eval")


@dataclass
class RunOptions:
    models: list[ModelSpec]
    threads: int = 4
    kronos_samples: int | None = None
    resume: bool = False
    offline: bool = False
    allow_precutoff_diagnostic: bool = False
    base_seed: int = BASE_SEED
    device: str = "cpu"
    assets: list[str] | None = None
    time_budget_minutes: int | None = None
    adapter_loader: Callable[..., FoundationAdapter] = field(default=load_adapter)


def first_test_day_index(total_days: int) -> int:
    return total_days - TEST_ORIGINS


def _assets_for(
    spec: ModelSpec,
    datasets: dict[str, AssetDataset],
    plan: dict[str, object],
    requested: list[str] | None = None,
) -> list[str]:
    assets = sorted(datasets)
    if requested:
        return [asset for asset in assets if asset in requested]
    restricted = (
        plan.get("kronos_small_assets") if spec.name == "kronos_small_zs" else None
    )
    if isinstance(restricted, list) and restricted:
        assets = [asset for asset in assets if asset in restricted]
    return assets


def run_walk_forward(
    datasets: dict[str, AssetDataset], run_directory: Path, options: RunOptions
) -> dict[str, dict[str, dict[str, object]]]:
    if options.device != "cpu":
        rejected = [
            spec.name
            for spec in options.models
            if spec.adapter is not AdapterKind.KRONOS
        ]
        if rejected:
            raise FmEvalError(
                f"device {options.device} is only allowed for Kronos models"
            )
    paths_root = run_directory / PATHS_DIRECTORY
    status: dict[str, dict[str, dict[str, object]]] = {}
    status_path = run_directory / RUN_STATUS_FILE
    if options.resume and status_path.is_file():
        previous = read_json(status_path)
        if isinstance(previous, dict):
            status.update(previous)
    classical_status = status.setdefault(CLASSICAL_DIRECTORY, {})
    for asset in sorted(datasets):
        target = asset_file(paths_root / CLASSICAL_DIRECTORY, asset)
        if options.resume and target.is_file():
            continue
        started = time.perf_counter()
        try:
            save_arrays(target, classical_arrays(datasets[asset]))
            classical_status[asset] = {
                "status": "completed",
                "seconds": round(time.perf_counter() - started, 1),
            }
        except (EvaluationError, VarError) as error:
            classical_status[asset] = {"status": "failed", "reason": str(error)}
        write_json(status_path, status)
        logger.info("classical %s %s", asset, classical_status[asset]["status"])
    plan = read_kronos_plan(run_directory / BENCHMARK_FILE)
    for spec in options.models:
        model_status = status.setdefault(spec.name, {})
        assets = _assets_for(spec, datasets, plan, options.assets)
        blocked = [
            asset
            for asset in assets
            if not verify_post_cutoff(
                spec,
                datasets[asset].series.days[
                    first_test_day_index(len(datasets[asset].series))
                ],
            )
        ]
        if blocked and not options.allow_precutoff_diagnostic:
            for asset in assets:
                model_status[asset] = {
                    "status": "skipped",
                    "reason": "test window overlaps the training cutoff",
                }
            write_json(status_path, status)
            continue
        pending = [
            asset
            for asset in assets
            if not (
                options.resume and asset_file(paths_root / spec.name, asset).is_file()
            )
        ]
        if not pending:
            continue
        samples = int(
            options.kronos_samples or plan.get("samples") or KRONOS_DEFAULT_SAMPLES
        )
        adapter = None
        budget_minutes = options.time_budget_minutes or spec.max_minutes
        deadline = time.perf_counter() + budget_minutes * 60
        completed_now: set[str] = set()
        try:
            if spec.pathway is not Pathway.ENSEMBLE:
                adapter = options.adapter_loader(
                    spec, options.threads, options.offline, options.device
                )
            for asset in pending:
                started = time.perf_counter()
                try:
                    arrays = _run_one(
                        spec,
                        adapter,
                        datasets[asset],
                        run_directory,
                        samples,
                        options.base_seed,
                        deadline,
                    )
                except ResourceLimitError:
                    raise
                except (FmEvalError, VarError, ValueError) as error:
                    model_status[asset] = {"status": "failed", "reason": str(error)}
                    logger.error("%s %s failed: %s", spec.name, asset, error)
                    write_json(status_path, status)
                    continue
                arrays["seconds"] = np.array(time.perf_counter() - started)
                arrays["peak_rss_bytes"] = np.array(current_rss(), dtype=np.int64)
                save_arrays(asset_file(paths_root / spec.name, asset), arrays)
                completed_now.add(asset)
                model_status[asset] = {
                    "status": "completed",
                    "seconds": round(time.perf_counter() - started, 1),
                    "precutoff_diagnostic": asset in blocked,
                }
                if spec.pathway is Pathway.OHLCV_PATHS:
                    model_status[asset]["samples"] = samples
                    model_status[asset]["device"] = options.device
                write_json(status_path, status)
                logger.info(
                    "%s %s completed in %.1fs",
                    spec.name,
                    asset,
                    time.perf_counter() - started,
                )
        except FmEvalError as error:
            for asset in pending:
                if asset not in completed_now:
                    model_status[asset] = {"status": "failed", "reason": str(error)}
            logger.error("%s stopped: %s", spec.name, error)
        finally:
            if adapter is not None:
                adapter.close()
            write_json(status_path, status)
    return status


def _run_one(
    spec: ModelSpec,
    adapter: FoundationAdapter | None,
    dataset: AssetDataset,
    run_directory: Path,
    samples: int,
    base_seed: int,
    deadline: float | None = None,
) -> dict[str, np.ndarray]:
    if spec.pathway is Pathway.ENSEMBLE:
        return run_ensemble(spec, dataset, run_directory)
    if adapter is None:
        raise FmEvalError(f"{spec.name}: adapter is not loaded")
    if spec.pathway is Pathway.LOG_RV:
        return run_log_rv(adapter, spec, dataset, deadline)
    if spec.pathway is Pathway.RETURN_QUANTILES:
        return run_return_quantiles(adapter, spec, dataset, deadline)
    return run_ohlcv_paths(adapter, spec, dataset, samples, base_seed, deadline)
