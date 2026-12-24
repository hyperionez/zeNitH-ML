import ast
import logging
import math
import sys
import types
import uuid
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import psycopg
import pytest

from ml_worker.risk import evaluate as evaluate_module
from ml_worker.risk import forecast as forecast_module
from ml_worker.risk.evaluation import (
    EvaluationError,
    HorizonResult,
    ModelScore,
)
from ml_worker.risk.evaluation import (
    model_confidence_set as risk_model_confidence_set,
)
from ml_worker.risk.forecast import EXIT_ABORTED, asset_drafts, run_daily
from ml_worker.risk.forecast_drafts import champion_variance
from ml_worker.risk.foundation import (
    CHRONOS3_TINY_CUTOFF_DAY,
    CHRONOS3_TINY_MODEL,
    CHRONOS3_TINY_REPO,
    CHRONOS3_TINY_REVISION,
    CONTAMINATION_MARGIN,
    CachedChronosLoader,
    Chronos3TinyPredictor,
    ChronosForecastPath,
    FoundationSettings,
    chronos3_walk_forward,
    chronos_eligible,
    chronos_params,
    duan_smearing,
)
from ml_worker.risk.models import EwmaModel, ModelError
from ml_worker.risk.series import DailySeries
from ml_worker.risk.store import ModelRunRecord

REPO_ROOT = Path(__file__).resolve().parents[1]
ML_WORKER_ROOT = REPO_ROOT / "src" / "ml_worker"
CANARY_SECRET = "SUPER_SECRET_CHRONOS_TOKEN_8842"
CANARY_DB_URL = f"postgresql://ledger_ml:{CANARY_SECRET}@127.0.0.1:1/ledger"


def make_daily_series(
    days_count: int = 750,
    end_day: date = date(2026, 12, 19),
    asset: str = "AAA",
    seed: int = 91,
) -> DailySeries:
    generator = np.random.default_rng(seed)
    start_day = end_day - timedelta(days=days_count - 1)
    days = tuple(start_day + timedelta(days=offset) for offset in range(days_count))
    returns = generator.normal(0.0, 0.02, size=days_count)
    realized = np.maximum(generator.gamma(2.0, 0.0002, size=days_count), 1e-6)
    range_var = np.maximum(
        realized * generator.uniform(0.7, 1.3, size=days_count), 1e-6
    )
    return DailySeries(asset, days, returns, realized, range_var)


def test_foundation_settings_rejects_bad_revisions_ascii_threads_and_booleans() -> None:
    defaults = FoundationSettings.from_environment({})
    assert defaults.enabled is True
    assert defaults.offline is False
    assert defaults.threads == 4
    assert defaults.revision == CHRONOS3_TINY_REVISION

    bad_revisions = [
        "",
        "   ",
        "main",
        "v3.0.0",
        CHRONOS3_TINY_REVISION.upper(),
        CHRONOS3_TINY_REVISION[:-1],
        CHRONOS3_TINY_REVISION + "a",
        "../" + CHRONOS3_TINY_REVISION[3:],
        "g" * 40,
        CHRONOS3_TINY_REVISION[:20] + "\x00" + CHRONOS3_TINY_REVISION[21:],
        "54f1ce6f9b179e4d276c025ba91ccb17c93df235;rm",
    ]
    for bad_revision in bad_revisions:
        with pytest.raises(ModelError):
            FoundationSettings.from_environment({"ML_CHRONOS_REVISION": bad_revision})

    bad_threads = [
        "",
        "   ",
        "0",
        "-1",
        "17",
        "100",
        "4.0",
        "four",
        "4;id",
    ]
    for bad_thread in bad_threads:
        with pytest.raises(ModelError):
            FoundationSettings.from_environment({"ML_CHRONOS_THREADS": bad_thread})

    for variable_name in ("ML_CHRONOS_ENABLED", "ML_CHRONOS_OFFLINE"):
        for bad_bool in ("maybe", "2", "on", "off", "enabled", "true;false"):
            with pytest.raises(ModelError):
                FoundationSettings.from_environment({variable_name: bad_bool})


def test_foundation_settings_rejects_unicode_digits_in_threads_as_model_error() -> None:
    for unicode_thread in ("\xb2", "\u00b3", "\u0664"):
        with pytest.raises(ModelError):
            FoundationSettings.from_environment({"ML_CHRONOS_THREADS": unicode_thread})


def test_foundation_settings_direct_construction_enforces_pin_and_thread_bounds() -> (
    None
):
    with pytest.raises(ModelError):
        FoundationSettings(revision="main")
    with pytest.raises(ModelError):
        FoundationSettings(threads=0)
    with pytest.raises(ModelError):
        FoundationSettings(threads=17)
    with pytest.raises(ModelError):
        FoundationSettings(threads=True)
    with pytest.raises(ModelError):
        FoundationSettings(enabled=1)
    with pytest.raises(ModelError):
        FoundationSettings(offline="false")

    series = make_daily_series(
        days_count=750, end_day=date(2026, 12, 19), asset="AAA", seed=13
    )
    with pytest.raises(ModelError):
        evaluate_module.evaluate_series(
            series,
            chronos_loader=lambda: None,
            chronos_revision="main",
        )


def test_invalid_foundation_env_aborts_cli_before_database_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ML_CHRONOS_REVISION", "main")
    monkeypatch.setenv("ML_DATABASE_URL", CANARY_DB_URL)

    def fail_connect(*_args: object, **_kwargs: object) -> object:
        raise AssertionError(
            "database connect must not be called when settings are invalid"
        )

    monkeypatch.setattr(psycopg, "connect", fail_connect)
    assert (
        forecast_module._run_once(lambda: datetime(2026, 12, 20, 0, 10, tzinfo=UTC))
        == EXIT_ABORTED
    )
    assert evaluate_module.main(["--asset", "BTC"]) == EXIT_ABORTED


def test_chronos_predictor_offline_never_downloads_and_never_passes_trust_remote_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    predict_kwargs: list[dict[str, object]] = []

    class FakeTensor:
        def __init__(self, array: np.ndarray) -> None:
            self._array = array

        def double(self) -> "FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._array

    class FakeTorch(types.ModuleType):
        def __init__(self) -> None:
            super().__init__("torch")
            self.threads_set: int | None = None

        def set_num_threads(self, count: int) -> None:
            self.threads_set = count

        def tensor(self, data: object) -> FakeTensor:
            return FakeTensor(np.asarray(data, dtype=float))

    class FakePipelineInstance:
        def predict_quantiles(
            self, chunk: list[object], **kwargs: object
        ) -> tuple[object, list[FakeTensor]]:
            predict_kwargs.append(dict(kwargs))
            medians = [FakeTensor(np.full(7, -8.0, dtype=float)) for _ in chunk]
            return None, medians

    class OfflineMissingPipeline:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> object:
            calls.append((args, dict(kwargs)))
            raise FileNotFoundError("cache miss")

    fake_torch = FakeTorch()
    fake_chronos = types.ModuleType("chronos")
    fake_chronos.BaseChronosPipeline = OfflineMissingPipeline
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "chronos", fake_chronos)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    offline_settings = FoundationSettings(
        enabled=True, offline=True, threads=2, revision=CHRONOS3_TINY_REVISION
    )
    with pytest.raises(ModelError, match="local cache"):
        Chronos3TinyPredictor(offline_settings)

    assert len(calls) == 1
    assert calls[0][0] == (CHRONOS3_TINY_REPO,)
    assert calls[0][1]["local_files_only"] is True
    assert calls[0][1]["revision"] == CHRONOS3_TINY_REVISION
    assert "trust_remote_code" not in calls[0][1]
    assert all(entry[1].get("local_files_only") is True for entry in calls)
    assert fake_torch.threads_set == 2

    calls.clear()

    class CacheHitPipeline:
        @classmethod
        def from_pretrained(
            cls, *args: object, **kwargs: object
        ) -> FakePipelineInstance:
            calls.append((args, dict(kwargs)))
            return FakePipelineInstance()

    fake_chronos.BaseChronosPipeline = CacheHitPipeline
    predictor = Chronos3TinyPredictor(offline_settings)
    try:
        output = predictor.predict_log_rv_medians([np.full(64, -8.0)])
        assert output.shape == (1, 7)
    finally:
        predictor.close()

    assert len(calls) == 1
    assert calls[0][1]["local_files_only"] is True
    assert "trust_remote_code" not in calls[0][1]
    assert len(predict_kwargs) == 1
    assert predict_kwargs[0]["cross_learning"] is False


def test_chronos_loader_handles_non_oserror_cache_corruption_and_httpx_network_failures() -> (
    None
):
    class SimulatedCorruptedCacheError(Exception):
        pass

    class CorruptPipeline:
        @classmethod
        def from_pretrained(cls, *_args: object, **_kwargs: object) -> object:
            raise SimulatedCorruptedCacheError(f"corrupt cache {CANARY_SECRET}")

    offline_settings = FoundationSettings(
        enabled=True, offline=True, threads=2, revision=CHRONOS3_TINY_REVISION
    )
    with pytest.raises(ModelError) as offline_error:
        Chronos3TinyPredictor._load(CorruptPipeline, offline_settings)
    assert CANARY_SECRET not in str(offline_error.value)
    assert offline_error.value.__cause__ is None
    assert offline_error.value.__suppress_context__ is True

    class HttpxFailingPipeline:
        @classmethod
        def from_pretrained(cls, *_args: object, **kwargs: object) -> object:
            if kwargs.get("local_files_only"):
                raise FileNotFoundError("not cached")
            raise httpx.ConnectError(f"connection refused {CANARY_SECRET}")

    online_settings = FoundationSettings(
        enabled=True, offline=False, threads=2, revision=CHRONOS3_TINY_REVISION
    )
    with pytest.raises(ModelError) as online_error:
        Chronos3TinyPredictor._load(HttpxFailingPipeline, online_settings)
    assert CANARY_SECRET not in str(online_error.value)
    assert online_error.value.__cause__ is None
    assert online_error.value.__suppress_context__ is True

    loader = CachedChronosLoader(
        lambda: (_ for _ in ()).throw(httpx.ConnectError(CANARY_SECRET))
    )
    with pytest.raises(ModelError) as loader_error:
        loader()
    assert CANARY_SECRET not in str(loader_error.value)
    assert loader_error.value.__cause__ is None
    assert loader_error.value.__suppress_context__ is True


def test_fallback_reason_is_class_name_only_and_forecasts_never_point_to_chronos_run_id() -> (
    None
):
    series = make_daily_series(
        days_count=750, end_day=date(2026, 12, 19), asset="AAA", seed=17
    )
    valid_from = datetime(2026, 12, 20, 0, 0, 0, tzinfo=UTC)
    stored_runs: list[tuple[uuid.UUID, ModelRunRecord]] = []

    def fake_run_store(records: Sequence[ModelRunRecord]) -> list[uuid.UUID]:
        assigned = [uuid.uuid4() for _ in records]
        for run_id, record in zip(assigned, records, strict=True):
            stored_runs.append((run_id, record))
        return assigned

    origins_h1 = np.arange(len(series) - 365, len(series), dtype=int)
    origins_h7 = np.arange(len(series) - 371, len(series) - 6, dtype=int)
    realized_h1 = series.realized_variance[origins_h1]
    realized_h7 = np.array(
        [
            float(np.sum(series.realized_variance[origin : origin + 7]))
            for origin in origins_h7
        ]
    )

    chronos_h1_broken = ChronosForecastPath(
        CHRONOS3_TINY_MODEL,
        4,
        1,
        origins_h1,
        realized_h1.copy(),
        realized_h1.copy(),
        0,
        live_variance=None,
    )
    chronos_h7_broken = ChronosForecastPath(
        CHRONOS3_TINY_MODEL,
        4,
        7,
        origins_h7,
        realized_h7.copy(),
        realized_h7.copy(),
        0,
        live_variance=float("nan"),
    )
    score_h1 = ModelScore(
        CHRONOS3_TINY_MODEL, 4, 1, len(origins_h1), 0.1, 0.01, 0.0, 1.0, 0.9, 0
    )
    score_h7 = ModelScore(
        CHRONOS3_TINY_MODEL, 4, 7, len(origins_h7), 0.1, 0.01, 0.0, 1.0, 0.9, 0
    )
    fake_results = [
        (
            HorizonResult(1, (score_h1,), CHRONOS3_TINY_MODEL),
            {
                CHRONOS3_TINY_MODEL: chronos_params(
                    CHRONOS3_TINY_REVISION, [1.0] * 7, "ewma"
                )
            },
            chronos_h1_broken,
        ),
        (
            HorizonResult(7, (score_h7,), CHRONOS3_TINY_MODEL),
            {
                CHRONOS3_TINY_MODEL: chronos_params(
                    CHRONOS3_TINY_REVISION, [1.0] * 7, "unknown_evil_model"
                )
            },
            chronos_h7_broken,
        ),
    ]

    with patch.object(forecast_module, "evaluate_series", return_value=fake_results):
        drafts = asset_drafts(
            series,
            valid_from,
            fake_run_store,
            "abc1234",
            chronos_loader=lambda: None,
            chronos_revision=CHRONOS3_TINY_REVISION,
        )

    runs_by_id = dict(stored_runs)
    chronos_ids = {
        run_id for run_id, record in stored_runs if CHRONOS3_TINY_MODEL in record.model
    }
    assert len(chronos_ids) >= 3
    assert len(drafts) == 6
    for draft in drafts:
        assert draft.model_run_id not in chronos_ids
        linked = runs_by_id[draft.model_run_id]
        assert linked.champion is False
        assert linked.model in ("ewma", "fhs_aci_ewma")
        reason = linked.params.get("fallback_reason")
        assert isinstance(reason, str)
        assert reason == "ModelError"
        assert " " not in reason
        assert CANARY_SECRET not in reason


def test_extreme_live_variance_exceeding_max_forecast_value_triggers_honest_fallback() -> (
    None
):
    series = make_daily_series(
        days_count=750, end_day=date(2026, 12, 19), asset="AAA", seed=19
    )
    valid_from = datetime(2026, 12, 20, 0, 0, 0, tzinfo=UTC)
    stored_runs: list[tuple[uuid.UUID, ModelRunRecord]] = []

    def fake_run_store(records: Sequence[ModelRunRecord]) -> list[uuid.UUID]:
        assigned = [uuid.uuid4() for _ in records]
        for run_id, record in zip(assigned, records, strict=True):
            stored_runs.append((run_id, record))
        return assigned

    origins_h1 = np.arange(len(series) - 365, len(series), dtype=int)
    origins_h7 = np.arange(len(series) - 371, len(series) - 6, dtype=int)
    realized_h1 = series.realized_variance[origins_h1]
    realized_h7 = np.array(
        [
            float(np.sum(series.realized_variance[origin : origin + 7]))
            for origin in origins_h7
        ]
    )

    extreme_h1 = ChronosForecastPath(
        CHRONOS3_TINY_MODEL,
        4,
        1,
        origins_h1,
        realized_h1.copy(),
        realized_h1.copy(),
        0,
        live_variance=1e14,
    )
    extreme_h7 = ChronosForecastPath(
        CHRONOS3_TINY_MODEL,
        4,
        7,
        origins_h7,
        realized_h7.copy(),
        realized_h7.copy(),
        0,
        live_variance=1e14,
    )
    score_h1 = ModelScore(
        CHRONOS3_TINY_MODEL, 4, 1, len(origins_h1), 0.1, 0.01, 0.0, 1.0, 0.9, 0
    )
    score_h7 = ModelScore(
        CHRONOS3_TINY_MODEL, 4, 7, len(origins_h7), 0.1, 0.01, 0.0, 1.0, 0.9, 0
    )
    fake_results = [
        (
            HorizonResult(1, (score_h1,), CHRONOS3_TINY_MODEL),
            {
                CHRONOS3_TINY_MODEL: chronos_params(
                    CHRONOS3_TINY_REVISION, [1.0] * 7, "ewma"
                )
            },
            extreme_h1,
        ),
        (
            HorizonResult(7, (score_h7,), CHRONOS3_TINY_MODEL),
            {
                CHRONOS3_TINY_MODEL: chronos_params(
                    CHRONOS3_TINY_REVISION, [1.0] * 7, "ewma"
                )
            },
            extreme_h7,
        ),
    ]

    with patch.object(forecast_module, "evaluate_series", return_value=fake_results):
        drafts = asset_drafts(
            series,
            valid_from,
            fake_run_store,
            "abc1234",
            chronos_loader=lambda: None,
            chronos_revision=CHRONOS3_TINY_REVISION,
        )

    runs_by_id = dict(stored_runs)
    for draft in drafts:
        linked = runs_by_id[draft.model_run_id]
        assert linked.champion is False
        assert CHRONOS3_TINY_MODEL not in linked.model


def test_champion_variance_rejects_bool_negative_zero_nan_and_tampered_fallback_name() -> (
    None
):
    series = make_daily_series(
        days_count=100, end_day=date(2026, 12, 19), asset="AAA", seed=23
    )
    for bad_live in (None, float("nan"), float("inf"), -float("inf"), 0.0, -0.01, True):
        path = types.SimpleNamespace(live_variance=bad_live)
        variance, fallback_model, reason = champion_variance(
            series,
            CHRONOS3_TINY_MODEL,
            {CHRONOS3_TINY_MODEL: {"fallback_model": "../not_a_model"}},
            path,
            1,
        )
        assert math.isfinite(variance) and variance > 0
        assert isinstance(fallback_model, EwmaModel)
        assert reason == "ModelError"


def test_chronos_eligibility_boundary_and_walk_forward_anti_lookahead() -> None:
    cutoff_plus_30 = CHRONOS3_TINY_CUTOFF_DAY + CONTAMINATION_MARGIN
    end_at_boundary = cutoff_plus_30 + timedelta(days=370)
    boundary_series = make_daily_series(
        days_count=750, end_day=end_at_boundary, seed=31
    )
    assert boundary_series.days[len(boundary_series) - 365 - 7 + 1] == cutoff_plus_30
    assert chronos_eligible(boundary_series) is False

    safe_series = make_daily_series(
        days_count=750, end_day=end_at_boundary + timedelta(days=1), seed=31
    )
    assert chronos_eligible(safe_series) is True

    short_series = make_daily_series(
        days_count=200, end_day=date(2026, 12, 19), seed=31
    )
    assert chronos_eligible(short_series) is False

    mutated = DailySeries(
        safe_series.asset,
        safe_series.days,
        safe_series.returns.copy(),
        safe_series.realized_variance.copy(),
        safe_series.range_variance.copy(),
    )
    split_origin = len(safe_series) - 10
    mutated.realized_variance[split_origin:] = (
        safe_series.realized_variance[split_origin:] * 1000.0
    )

    class DeterministicPredictor:
        def predict_log_rv_medians(self, contexts: Sequence[np.ndarray]) -> np.ndarray:
            return np.array(
                [[float(np.mean(context[-10:]))] * 7 for context in contexts],
                dtype=float,
            )

        def close(self) -> None:
            return None

    sweep_base = chronos3_walk_forward(safe_series, DeterministicPredictor())
    sweep_mutated = chronos3_walk_forward(mutated, DeterministicPredictor())
    base_h1 = sweep_base.paths[1]
    mutated_h1 = sweep_mutated.paths[1]
    before_mask = base_h1.origins <= split_origin
    assert np.array_equal(
        base_h1.forecasts[before_mask], mutated_h1.forecasts[before_mask]
    )

    targets = np.full(400, -8.0, dtype=float)
    origins = np.arange(100, 401, dtype=int)
    extreme_preds = np.full((len(origins), 7), -8.0, dtype=float)
    extreme_preds[-1, 0] = 750.0
    extreme_preds[-1, 1] = float("nan")
    extreme_preds[-1, 2] = float("inf")
    variances, _, _ = duan_smearing(targets, origins, extreme_preds)
    assert np.isnan(variances[-1, 0])
    assert np.isnan(variances[-1, 1])
    assert np.isnan(variances[-1, 2])


def test_risk_mcs_rejects_nan_and_inf_losses() -> None:
    nan_losses = np.array(
        [[0.2, 0.3], [0.21, float("nan")], [0.19, 0.32], [0.22, 0.35], [0.20, 0.31]],
        dtype=float,
    )
    with pytest.raises((EvaluationError, ValueError)):
        risk_model_confidence_set(nan_losses, ["ewma", "broken"], resamples=100)

    inf_losses = np.array(
        [[0.2, 0.3], [0.21, float("inf")], [0.19, 0.32], [0.22, 0.35], [0.20, 0.31]],
        dtype=float,
    )
    with pytest.raises((EvaluationError, ValueError)):
        risk_model_confidence_set(inf_losses, ["ewma", "broken"], resamples=100)

    neg_inf_single = np.array([[0.2], [-float("inf")], [0.3]], dtype=float)
    with pytest.raises((EvaluationError, ValueError)):
        risk_model_confidence_set(neg_inf_single, ["broken"], resamples=100)


def test_ml_worker_static_imports_forbid_fm_eval_tsfm_toto2_psutil_and_trust_remote_code_true() -> (
    None
):
    forbidden_roots = {"fm_eval", "tsfm_public", "toto2", "psutil", "granite_tsfm"}
    for source_path in sorted(ML_WORKER_ROOT.rglob("*.py")):
        content = source_path.read_text(encoding="utf-8")
        tree = ast.parse(content, filename=str(source_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level = alias.name.split(".", maxsplit=1)[0]
                    assert top_level not in forbidden_roots, (
                        f"forbidden import {alias.name} in {source_path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level = node.module.split(".", maxsplit=1)[0]
                assert top_level not in forbidden_roots, (
                    f"forbidden from-import {node.module} in {source_path}"
                )
            elif isinstance(node, ast.keyword) and node.arg == "trust_remote_code":
                assert (
                    isinstance(node.value, ast.Constant) and node.value.value is False
                ), f"trust_remote_code must never be True in {source_path}"


def test_run_daily_closes_chronos_loader_and_redacts_loader_secret_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    closed_count = 0

    class FailingCloseableLoader:
        def __call__(self) -> object:
            raise ModelError("chronos3_tiny_zs could not be loaded: RuntimeError")

        def close(self) -> None:
            nonlocal closed_count
            closed_count += 1

    class EmptyStore:
        def forecast_assets(self) -> list[str]:
            return []

        def has_correlation_snapshot(self, _as_of: date) -> bool:
            return True

        def has_regime_snapshot(self, _asset: str, _as_of: date) -> bool:
            return True

    loader = FailingCloseableLoader()
    with caplog.at_level(logging.WARNING, logger="ml_worker.risk"):
        report = run_daily(
            EmptyStore(),
            object(),
            lambda: datetime(2026, 12, 20, 0, 10, tzinfo=UTC),
            "abc1234",
            chronos_loader=loader,
            chronos_revision=CHRONOS3_TINY_REVISION,
        )
    assert report.failed == ()
    assert closed_count == 1
    assert CANARY_SECRET not in "\n".join(
        record.getMessage() for record in caplog.records
    )
