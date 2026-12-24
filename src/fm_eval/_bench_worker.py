import argparse
import json
import statistics
import sys
import threading
import time
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import numpy as np

from fm_eval import FmEvalError
from fm_eval.adapters import (
    SeriesInput,
    configure_offline,
    configure_threads,
    daily_stamps,
    optional_import,
)

SERIES_COUNT = 25
SAMPLE_INTERVAL_SECONDS = 0.05
TIMING_REPEATS = 3
KRONOS_TIMING_ORIGINS = 3
LIBRARY_MODULES = {
    "ttm_r2": "tsfm_public.models.tinytimemixer",
    "chronos3": "chronos",
    "toto2": "toto2",
    "kronos": "pandas",
}


class RssSampler:
    def __init__(self) -> None:
        psutil = optional_import("psutil", "fm-eval benchmark")
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.running = True
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self) -> None:
        while self.running:
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(SAMPLE_INTERVAL_SECONDS)

    def current(self) -> int:
        return int(self.process.memory_info().rss)

    def stop(self) -> int:
        self.running = False
        self.thread.join(timeout=1.0)
        info = self.process.memory_info()
        windows_peak = getattr(info, "peak_wset", None)
        peak = max(self.peak, info.rss)
        if windows_peak is not None:
            peak = max(peak, int(windows_peak))
        return int(peak)


def _latest_inputs(datasets: dict, spec: object, count: int) -> list[SeriesInput]:
    from fm_eval.registry import Pathway
    from fm_eval.transforms import EPSILON, log_realized_variance

    assets = sorted(datasets)
    items = []
    for index in range(count):
        series = datasets[assets[index % len(assets)]].series
        length = spec.context_length
        if spec.pathway is Pathway.RETURN_QUANTILES:
            items.append(SeriesInput(np.asarray(series.returns[-length:], dtype=float)))
            continue
        target = log_realized_variance(series.realized_variance)[-length:]
        log_range = np.log(np.asarray(series.range_variance, dtype=float) + EPSILON)[
            -length:
        ]
        items.append(
            SeriesInput(
                target, np.asarray(series.returns[-length:], dtype=float), log_range
            )
        )
    return items


def _kronos_call(
    adapter: object, dataset: object, origin: int, samples: int, spec: object
) -> float:
    series = dataset.series
    ordinals = [day.toordinal() for day in series.days]
    low = max(0, origin - spec.context_length)
    window = dataset.ohlcva.values[low:origin]
    history = daily_stamps(ordinals[low:origin])
    last_day = series.days[origin - 1]
    future = daily_stamps(
        [(last_day + timedelta(days=step)).toordinal() for step in range(1, 8)]
    )
    started = time.perf_counter()
    adapter.sample_paths(window, history, future, samples, 7)
    return time.perf_counter() - started


def measure(
    snapshot: Path, model: str, threads: int, samples: int, offline: bool
) -> dict[str, object]:
    configure_threads(threads)
    configure_offline(offline)
    from fm_eval.adapters import load_adapter
    from fm_eval.data import load_snapshot
    from fm_eval.registry import MODEL_REGISTRY, Pathway

    spec = MODEL_REGISTRY[model]
    _, datasets = load_snapshot(snapshot)
    optional_import("torch", model)
    module = LIBRARY_MODULES.get(spec.adapter.value)
    if module is not None:
        optional_import(module, model)
    sampler = RssSampler()
    baseline = sampler.current()
    started = time.perf_counter()
    adapter = load_adapter(spec, threads, offline)
    load_seconds = time.perf_counter() - started
    result: dict[str, object] = {
        "model": model,
        "threads": threads,
        "load_seconds": round(load_seconds, 3),
        "baseline_rss_bytes": baseline,
    }
    if spec.pathway is Pathway.OHLCV_PATHS:
        assets = sorted(datasets)
        started = time.perf_counter()
        for index in range(SERIES_COUNT):
            dataset = datasets[assets[index % len(assets)]]
            total = len(dataset.series)
            _kronos_call(adapter, dataset, total, samples, spec)
        result["inference_25_seconds"] = round(time.perf_counter() - started, 3)
        longest = max(datasets.values(), key=lambda item: len(item.series))
        total = len(longest.series)
        timings = [
            _kronos_call(adapter, longest, total - 186 + offset, 10, spec)
            for offset in range(KRONOS_TIMING_ORIGINS)
        ]
        result["seconds_per_micro_batch"] = round(statistics.median(timings), 4)
        result["timing_asset"] = longest.asset
        result["samples"] = samples
    else:
        inputs = _latest_inputs(datasets, spec, SERIES_COUNT)
        call = (
            adapter.predict_return_quantiles
            if spec.pathway is Pathway.RETURN_QUANTILES
            else adapter.predict_log_rv
        )
        started = time.perf_counter()
        call(inputs)
        result["inference_25_seconds"] = round(time.perf_counter() - started, 3)
        batch = _latest_inputs(datasets, spec, spec.batch_size)
        timings = []
        for _ in range(TIMING_REPEATS):
            started = time.perf_counter()
            call(batch)
            timings.append(time.perf_counter() - started)
        result["seconds_per_origin"] = round(
            statistics.median(timings) / spec.batch_size, 5
        )
    adapter.close()
    peak = sampler.stop()
    result["peak_rss_bytes"] = peak
    result["delta_rss_bytes"] = max(peak - baseline, 0)
    result["status"] = "ok"
    return result


def failure_reason(error: BaseException) -> str:
    if isinstance(error, FmEvalError):
        return f"{type(error).__name__}: {error}"
    return type(error).__name__


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fm-eval-bench-worker")
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args(argv)
    try:
        result = measure(
            arguments.snapshot,
            arguments.model,
            arguments.threads,
            arguments.samples,
            arguments.offline,
        )
    except (FmEvalError, ImportError, OSError, RuntimeError, ValueError) as error:
        result = {
            "model": arguments.model,
            "status": "failed",
            "reason": failure_reason(error),
        }
    arguments.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
