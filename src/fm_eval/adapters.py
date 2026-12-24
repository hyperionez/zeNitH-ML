import gc
import hashlib
import importlib
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from fm_eval import FmEvalError
from fm_eval.registry import AdapterKind, ModelSpec
from fm_eval.transforms import STEPS, pad_left_with_mask

KRONOS_REPO_ENVIRONMENT = "FM_KRONOS_REPO_DIR"
KRONOS_MICRO_BATCH = 10
KRONOS_TEMPERATURE = 1.0
KRONOS_TOP_K = 0
KRONOS_TOP_P = 0.9
KRONOS_CLIP = 5.0
KRONOS_NORMALIZATION_EPSILON = 1e-5
CHRONOS_CALL_ROWS = 64
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
GIT_TIMEOUT_SECONDS = 30
DEFAULT_DEVICE = "cpu"
SUPPORTED_DEVICES = ("cpu", "cuda")


@dataclass(frozen=True)
class LogRvPrediction:
    medians: np.ndarray
    levels: np.ndarray | None = None
    quantiles: np.ndarray | None = None


@dataclass(frozen=True)
class QuantilePrediction:
    levels: np.ndarray
    quantiles: np.ndarray


@dataclass(frozen=True)
class PathPrediction:
    paths: np.ndarray


@dataclass(frozen=True)
class SeriesInput:
    target: np.ndarray
    log_return: np.ndarray | None = None
    log_range_variance: np.ndarray | None = None


class FoundationAdapter(Protocol):
    spec: ModelSpec

    def predict_log_rv(self, inputs: Sequence[SeriesInput]) -> LogRvPrediction: ...

    def predict_return_quantiles(
        self, inputs: Sequence[SeriesInput]
    ) -> QuantilePrediction: ...

    def sample_paths(
        self,
        window: np.ndarray,
        history_stamps: np.ndarray,
        future_stamps: np.ndarray,
        samples: int,
        seed: int,
    ) -> PathPrediction: ...

    def close(self) -> None: ...


def configure_threads(threads: int) -> None:
    if threads < 1:
        raise FmEvalError("threads must be at least 1")
    for name in THREAD_VARIABLES:
        os.environ[name] = str(threads)


def configure_offline(offline: bool) -> None:
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"


def optional_import(module_name: str, owner: str) -> object:
    try:
        return importlib.import_module(module_name)
    except ImportError as error:
        raise FmEvalError(
            f"{owner}: optional dependency {module_name} is not installed"
        ) from error


def _torch(threads: int) -> object:
    torch = optional_import("torch", "fm-eval")
    torch.set_num_threads(threads)
    return torch


def origin_seed(base_seed: int, asset: str, origin: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{asset}:{origin}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _unsupported(spec: ModelSpec, operation: str) -> FmEvalError:
    return FmEvalError(f"{spec.name}: {operation} is not supported by this adapter")


class _BaseAdapter:
    def __init__(self, spec: ModelSpec, threads: int, offline: bool) -> None:
        self.spec = spec
        self.threads = threads
        self.offline = offline
        self.torch = _torch(threads)

    def predict_log_rv(self, inputs: Sequence[SeriesInput]) -> LogRvPrediction:
        raise _unsupported(self.spec, "log-RV forecasting")

    def predict_return_quantiles(
        self, inputs: Sequence[SeriesInput]
    ) -> QuantilePrediction:
        raise _unsupported(self.spec, "return quantiles")

    def sample_paths(
        self,
        window: np.ndarray,
        history_stamps: np.ndarray,
        future_stamps: np.ndarray,
        samples: int,
        seed: int,
    ) -> PathPrediction:
        raise _unsupported(self.spec, "path sampling")

    def close(self) -> None:
        for name in ("model", "pipeline", "tokenizer"):
            if hasattr(self, name):
                setattr(self, name, None)
        gc.collect()


class TtmR2Adapter(_BaseAdapter):
    def __init__(self, spec: ModelSpec, threads: int, offline: bool) -> None:
        super().__init__(spec, threads, offline)
        TinyTimeMixerForPrediction = optional_import(
            "tsfm_public.models.tinytimemixer", spec.name
        ).TinyTimeMixerForPrediction

        self.model = TinyTimeMixerForPrediction.from_pretrained(
            spec.hf_repository, revision=spec.hf_revision, local_files_only=offline
        )
        self.model.eval()
        config = self.model.config
        if (
            int(config.context_length) != spec.context_length
            or int(config.prediction_length) < STEPS
        ):
            raise FmEvalError(
                f"{spec.name}: checkpoint context or horizon does not match the spec"
            )

    def predict_log_rv(self, inputs: Sequence[SeriesInput]) -> LogRvPrediction:
        torch = self.torch
        rows = []
        for start in range(0, len(inputs), self.spec.batch_size):
            chunk = inputs[start : start + self.spec.batch_size]
            padded = [
                pad_left_with_mask(item.target, self.spec.context_length)
                for item in chunk
            ]
            values = torch.tensor(
                np.stack([pair[0] for pair in padded])[:, :, None], dtype=torch.float32
            )
            masks = torch.tensor(
                np.stack([pair[1] for pair in padded])[:, :, None], dtype=torch.float32
            )
            with torch.no_grad():
                output = self.model(
                    past_values=values, past_observed_mask=masks, return_loss=False
                )
            rows.append(output.prediction_outputs[:, :STEPS, 0].double().numpy())
        return LogRvPrediction(np.concatenate(rows, axis=0))


class Chronos3Adapter(_BaseAdapter):
    def __init__(self, spec: ModelSpec, threads: int, offline: bool) -> None:
        super().__init__(spec, threads, offline)
        BaseChronosPipeline = optional_import("chronos", spec.name).BaseChronosPipeline

        self.pipeline = BaseChronosPipeline.from_pretrained(
            spec.hf_repository,
            revision=spec.hf_revision,
            device_map="cpu",
            local_files_only=offline,
        )
        self.levels = np.array(self.pipeline.quantiles, dtype=float)

    def _quantiles(self, inputs: Sequence[SeriesInput], covariates: bool) -> np.ndarray:
        rows = []
        for start in range(0, len(inputs), CHRONOS_CALL_ROWS):
            chunk = inputs[start : start + CHRONOS_CALL_ROWS]
            if covariates:
                payload: list[object] = [
                    {
                        "target": item.target.astype(np.float32),
                        "past_covariates": {
                            "log_return": np.asarray(item.log_return, dtype=np.float32),
                            "log_range_rv": np.asarray(
                                item.log_range_variance, dtype=np.float32
                            ),
                        },
                    }
                    for item in chunk
                ]
            else:
                payload = [
                    self.torch.tensor(item.target, dtype=self.torch.float32)
                    for item in chunk
                ]
            quantiles, _ = self.pipeline.predict_quantiles(
                payload,
                prediction_length=STEPS,
                quantile_levels=list(self.levels),
                batch_size=self.spec.batch_size,
                cross_learning=False,
            )
            rows.extend(np.asarray(item[0].double().numpy()) for item in quantiles)
        return np.stack(rows)

    def predict_log_rv(self, inputs: Sequence[SeriesInput]) -> LogRvPrediction:
        quantiles = self._quantiles(inputs, self.spec.covariates)
        median_index = int(np.argmin(np.abs(self.levels - 0.5)))
        return LogRvPrediction(quantiles[:, :, median_index], self.levels, quantiles)

    def predict_return_quantiles(
        self, inputs: Sequence[SeriesInput]
    ) -> QuantilePrediction:
        return QuantilePrediction(self.levels, self._quantiles(inputs, False))


class Toto2Adapter(_BaseAdapter):
    def __init__(self, spec: ModelSpec, threads: int, offline: bool) -> None:
        super().__init__(spec, threads, offline)
        Toto2Model = optional_import("toto2", spec.name).Toto2Model

        self.model = Toto2Model.from_pretrained(
            spec.hf_repository, revision=spec.hf_revision, local_files_only=offline
        )
        self.model.eval()
        self.patch_size = int(self.model.config.patch_size)

    def predict_log_rv(self, inputs: Sequence[SeriesInput]) -> LogRvPrediction:
        torch = self.torch
        rows = []
        for start in range(0, len(inputs), self.spec.batch_size):
            chunk = inputs[start : start + self.spec.batch_size]
            longest = max(len(item.target) for item in chunk)
            length = int(math.ceil(longest / self.patch_size) * self.patch_size)
            padded = [pad_left_with_mask(item.target, length) for item in chunk]
            target = torch.tensor(
                np.stack([pair[0] for pair in padded])[:, None, :], dtype=torch.float32
            )
            mask = torch.tensor(
                np.stack([pair[1] for pair in padded])[:, None, :] > 0.5
            )
            series_ids = torch.zeros(len(chunk), 1, dtype=torch.long)
            with torch.no_grad():
                quantiles = self.model.forecast(
                    {"target": target, "target_mask": mask, "series_ids": series_ids},
                    horizon=STEPS,
                    has_missing_values=True,
                )
            knots = list(self.model.output_head.knots)
            median = quantiles[knots.index(0.5), :, 0, :STEPS]
            rows.append(median.double().numpy())
        return LogRvPrediction(np.concatenate(rows, axis=0))


def verify_kronos_repository(
    spec: ModelSpec, environment: dict[str, str] | None = None
) -> Path:
    source = os.environ if environment is None else environment
    raw = source.get(KRONOS_REPO_ENVIRONMENT, "").strip()
    if not raw:
        raise FmEvalError(f"{KRONOS_REPO_ENVIRONMENT} is not set")
    directory = Path(raw).resolve()
    if not (directory / "model" / "kronos.py").is_file():
        raise FmEvalError("Kronos repository is missing model/kronos.py")
    try:
        head = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            [
                "git",
                "-C",
                str(directory),
                "status",
                "--porcelain",
                "--untracked-files=all",
            ],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        raise FmEvalError(
            f"Kronos repository cannot be verified: {type(error).__name__}"
        ) from error
    if head != spec.code_revision:
        raise FmEvalError("Kronos repository HEAD does not match the pinned commit")
    if status:
        raise FmEvalError("Kronos repository has local changes")
    return directory


class KronosAdapter(_BaseAdapter):
    def __init__(
        self, spec: ModelSpec, threads: int, offline: bool, device: str = DEFAULT_DEVICE
    ) -> None:
        super().__init__(spec, threads, offline)
        if device not in SUPPORTED_DEVICES:
            raise FmEvalError(f"device must be one of {', '.join(SUPPORTED_DEVICES)}")
        if device == "cuda" and not self.torch.cuda.is_available():
            raise FmEvalError("CUDA was requested but is not available")
        self.device = device
        directory = verify_kronos_repository(spec)
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
        kronos_module = optional_import("model.kronos", spec.name)
        Kronos = kronos_module.Kronos
        KronosTokenizer = kronos_module.KronosTokenizer
        auto_regressive_inference = kronos_module.auto_regressive_inference

        self.inference = auto_regressive_inference
        self.tokenizer = KronosTokenizer.from_pretrained(
            spec.tokenizer_repository,
            revision=spec.tokenizer_revision,
            local_files_only=offline,
        )
        self.model = Kronos.from_pretrained(
            spec.hf_repository, revision=spec.hf_revision, local_files_only=offline
        )
        self.tokenizer = self.tokenizer.to(device).eval()
        self.model = self.model.to(device).eval()

    def sample_paths(
        self,
        window: np.ndarray,
        history_stamps: np.ndarray,
        future_stamps: np.ndarray,
        samples: int,
        seed: int,
    ) -> PathPrediction:
        torch = self.torch
        values = np.asarray(window, dtype=np.float32)
        means = values.mean(axis=0)
        deviations = values.std(axis=0)
        scale = deviations + KRONOS_NORMALIZATION_EPSILON
        normalized = np.clip((values - means) / scale, -KRONOS_CLIP, KRONOS_CLIP)
        torch.manual_seed(seed)
        collected = []
        remaining = samples
        while remaining > 0:
            batch = min(KRONOS_MICRO_BATCH, remaining)
            inputs = torch.tensor(
                np.repeat(normalized[None], batch, axis=0),
                dtype=torch.float32,
                device=self.device,
            )
            past = torch.tensor(
                np.repeat(history_stamps[None], batch, axis=0),
                dtype=torch.float32,
                device=self.device,
            )
            future = torch.tensor(
                np.repeat(future_stamps[None], batch, axis=0),
                dtype=torch.float32,
                device=self.device,
            )
            predictions = self.inference(
                self.tokenizer,
                self.model,
                inputs,
                past,
                future,
                self.spec.context_length,
                STEPS,
                KRONOS_CLIP,
                KRONOS_TEMPERATURE,
                KRONOS_TOP_K,
                KRONOS_TOP_P,
                1,
                False,
            )
            collected.append(np.asarray(predictions)[:, -STEPS:, :])
            remaining -= batch
        raw = np.concatenate(collected, axis=0).astype(float) * scale.astype(
            float
        ) + means.astype(float)
        return PathPrediction(raw)


def load_adapter(
    spec: ModelSpec, threads: int, offline: bool, device: str = DEFAULT_DEVICE
) -> FoundationAdapter:
    configure_offline(offline)
    if device != DEFAULT_DEVICE and spec.adapter is not AdapterKind.KRONOS:
        raise FmEvalError(f"{spec.name}: zero-shot evaluation runs on CPU only")
    if spec.adapter is AdapterKind.TTM_R2:
        return TtmR2Adapter(spec, threads, offline)
    if spec.adapter is AdapterKind.CHRONOS3:
        return Chronos3Adapter(spec, threads, offline)
    if spec.adapter is AdapterKind.TOTO2:
        return Toto2Adapter(spec, threads, offline)
    if spec.adapter is AdapterKind.KRONOS:
        return KronosAdapter(spec, threads, offline, device)
    raise FmEvalError(
        f"{spec.name}: adapter {spec.adapter.value} is parked or composite"
    )


def daily_stamps(ordinals: Sequence[int]) -> np.ndarray:
    from datetime import date

    rows = []
    for ordinal in ordinals:
        day = date.fromordinal(int(ordinal))
        rows.append((0.0, 0.0, float(day.weekday()), float(day.day), float(day.month)))
    return np.array(rows, dtype=np.float32).reshape(len(rows), 5)
