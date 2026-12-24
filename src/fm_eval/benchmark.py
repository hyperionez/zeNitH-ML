import json
import logging
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from fm_eval.data import AssetDataset
from fm_eval.registry import ModelSpec, Pathway
from fm_eval.transforms import TEST_ORIGINS, sweep_start

WORKER_MODULE = "fm_eval._bench_worker"
WORKER_TIMEOUT_SECONDS = 45 * 60
G5_SECONDS_TARGET = 60.0
G5_SECONDS_HARD_CAP = 120.0
G5_DELTA_RSS_BYTES = int(1.5 * 1024**3)
G5_DELTA_RSS_TARGET_BYTES = int(1.0 * 1024**3)
KRONOS_SAMPLES_HIGH = 50
KRONOS_SAMPLES_LOW = 30
KRONOS_FAST_MINUTES = 45.0
KRONOS_BUDGET_MINUTES = 90.0
KRONOS_MICRO_BATCH = 10
KRONOS_REPRESENTATIVE_ASSETS = ("BTC", "SUI", "ALGO")

logger = logging.getLogger("fm_eval")


@dataclass(frozen=True)
class BenchmarkMetrics:
    model: str
    status: str
    payload: dict[str, object]


def total_origins(
    spec: ModelSpec, datasets: dict[str, AssetDataset], assets: list[str] | None = None
) -> int:
    chosen = sorted(datasets) if assets is None else assets
    if spec.pathway is Pathway.LOG_RV:
        return sum(
            len(datasets[asset].series) - sweep_start(len(datasets[asset].series))
            for asset in chosen
        )
    return TEST_ORIGINS * len(chosen)


def kronos_minutes(
    entry: dict[str, object], samples: int, origins: int
) -> float | None:
    per_batch = entry.get("seconds_per_micro_batch")
    if not isinstance(per_batch, int | float):
        return None
    return float(per_batch) * math.ceil(samples / KRONOS_MICRO_BATCH) * origins / 60.0


def _spawn(
    snapshot: Path, spec: ModelSpec, threads: int, samples: int, offline: bool
) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as scratch:
        output = Path(scratch) / "result.json"
        command = [
            sys.executable,
            "-m",
            WORKER_MODULE,
            "--snapshot",
            str(snapshot),
            "--model",
            spec.name,
            "--threads",
            str(threads),
            "--samples",
            str(samples),
            "--output",
            str(output),
        ]
        if offline:
            command.append("--offline")
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=WORKER_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "model": spec.name,
                "status": "failed",
                "reason": "benchmark worker timed out",
            }
        if not output.is_file():
            return {
                "model": spec.name,
                "status": "failed",
                "reason": f"worker exited with code {completed.returncode}",
            }
        return json.loads(output.read_text(encoding="utf-8"))


def run_benchmark(
    snapshot: Path,
    datasets: dict[str, AssetDataset],
    models: list[ModelSpec],
    threads: int,
    samples: int,
    offline: bool,
) -> dict[str, object]:
    results: dict[str, dict[str, object]] = {}
    for spec in models:
        if spec.pathway is Pathway.ENSEMBLE:
            results[spec.name] = {
                "model": spec.name,
                "status": "composite",
                "components": list(spec.components),
            }
            continue
        logger.info("benchmark %s", spec.name)
        entry = _spawn(snapshot, spec, threads, samples, offline)
        origins = total_origins(spec, datasets)
        entry["origins_total"] = origins
        if entry.get("status") == "ok":
            if spec.pathway is Pathway.OHLCV_PATHS:
                entry["estimated_walk_forward_minutes"] = {
                    str(KRONOS_SAMPLES_HIGH): kronos_minutes(
                        entry, KRONOS_SAMPLES_HIGH, origins
                    ),
                    str(KRONOS_SAMPLES_LOW): kronos_minutes(
                        entry, KRONOS_SAMPLES_LOW, origins
                    ),
                }
            else:
                entry["estimated_walk_forward_minutes"] = (
                    float(entry["seconds_per_origin"]) * origins / 60.0
                )
            seconds = float(entry["inference_25_seconds"])
            delta = int(entry["delta_rss_bytes"])
            entry["g5_pass"] = (
                seconds <= G5_SECONDS_TARGET and delta <= G5_DELTA_RSS_BYTES
            )
            entry["g5_within_hard_cap"] = (
                seconds <= G5_SECONDS_HARD_CAP and delta <= G5_DELTA_RSS_BYTES
            )
            entry["rss_target_met"] = delta <= G5_DELTA_RSS_TARGET_BYTES
            entry["walk_forward_budget_minutes"] = spec.max_minutes
        results[spec.name] = entry
        logger.info("benchmark %s %s", spec.name, entry.get("status"))
    for entry in results.values():
        if entry.get("status") == "composite":
            component = results.get(entry["components"][1], {})
            entry["g5_pass"] = bool(component.get("g5_pass"))
    return {
        "threads": threads,
        "kronos_samples_measured": samples,
        "series_count": 25,
        "models": results,
        "kronos_plan": kronos_plan(results, datasets),
    }


def _minutes_or_inf(value: float | None) -> float:
    return math.inf if value is None else value


def kronos_plan(
    results: dict[str, dict[str, object]], datasets: dict[str, AssetDataset]
) -> dict[str, object]:
    small = results.get("kronos_small_zs")
    if not isinstance(small, dict) or small.get("status") != "ok":
        return {
            "samples": KRONOS_SAMPLES_LOW,
            "kronos_small_assets": None,
            "rule": "default, kronos_small not benchmarked",
        }
    origins = int(small["origins_total"])
    high = _minutes_or_inf(kronos_minutes(small, KRONOS_SAMPLES_HIGH, origins))
    low = _minutes_or_inf(kronos_minutes(small, KRONOS_SAMPLES_LOW, origins))
    if high < KRONOS_FAST_MINUTES:
        return {
            "samples": KRONOS_SAMPLES_HIGH,
            "kronos_small_assets": None,
            "rule": "M=50, estimate under 45 minutes",
        }
    if low <= KRONOS_BUDGET_MINUTES:
        return {
            "samples": KRONOS_SAMPLES_LOW,
            "kronos_small_assets": None,
            "rule": "M=30, M=50 estimate over 45 minutes",
        }
    representative = [
        asset for asset in KRONOS_REPRESENTATIVE_ASSETS if asset in datasets
    ]
    return {
        "samples": KRONOS_SAMPLES_LOW,
        "kronos_small_assets": representative,
        "rule": "Q4: M=30 still over 90 minutes, kronos_small on representative coins only",
        "estimated_minutes_representative": (
            kronos_minutes(
                small, KRONOS_SAMPLES_LOW, TEST_ORIGINS * len(representative)
            )
            or 0.0
        ),
    }


def read_kronos_plan(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    plan = payload.get("kronos_plan", {}) if isinstance(payload, dict) else {}
    return plan if isinstance(plan, dict) else {}
