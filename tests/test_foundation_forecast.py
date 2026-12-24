import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch
from uuid import UUID, uuid4

import numpy as np
import pytest

from ml_worker.risk import forecast as forecast_module
from ml_worker.risk import forecast_drafts as drafts_module
from ml_worker.risk.evaluate import TASK, VAR_TASK, evaluate_series
from ml_worker.risk.evaluation import (
    HORIZONS,
    HorizonResult,
    ModelScore,
    required_days,
)
from ml_worker.risk.forecast import (
    DAY,
    EXIT_ABORTED,
    EXIT_OK,
    SHORT_HISTORY_MIN_DAYS,
    asset_drafts,
    forecast_value,
    run_daily,
)
from ml_worker.risk.foundation import (
    CHRONOS3_TINY_COMPLEXITY,
    CHRONOS3_TINY_MODEL,
    CHRONOS3_TINY_REVISION,
    PREDICTION_STEPS,
    CachedChronosLoader,
    ChronosForecastPath,
    FoundationSettings,
    chronos_loader_from_settings,
    chronos_params,
)
from ml_worker.risk.models import EwmaModel, HarModel, ModelError
from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries, HourlyClose
from ml_worker.risk.store import ForecastDraft, ModelRunRecord, PostgresHistoryStore
from ml_worker.risk.var import (
    CoverageTest,
    VarBacktest,
    VarEstimate,
    estimate_var,
    ewma_standardized_residuals,
    next_alpha,
)


def make_series(
    asset: str = "BTC",
    end_day: date = date(2026, 12, 15),
    length: int = 740,
    seed: int = 81,
) -> DailySeries:
    rng = np.random.default_rng(seed)
    start_day = end_day - timedelta(days=length - 1)
    days = tuple(start_day + timedelta(days=offset) for offset in range(length))
    returns = rng.normal(0.0, 0.025, size=length)
    realized = np.maximum(returns**2 * 1.1, VARIANCE_FLOOR)
    ranges = np.maximum(realized * 0.9, VARIANCE_FLOOR)
    return DailySeries(asset, days, returns, realized, ranges)


def make_hourly_closes(
    end_day: date, day_count: int, start_price: float = 100.0
) -> list[HourlyClose]:
    rng = np.random.default_rng(29)
    first_day = end_day - timedelta(days=day_count)
    price = start_price
    closes: list[HourlyClose] = []
    for day_offset in range(day_count + 1):
        current = first_day + timedelta(days=day_offset)
        day_start = datetime(current.year, current.month, current.day, 0, 0, tzinfo=UTC)
        for hour in range(24):
            price = max(1.0, price * math.exp(float(rng.normal(0.0, 0.004))))
            closes.append(
                HourlyClose(
                    hour_start=day_start + timedelta(hours=hour),
                    close=price,
                    high=price * 1.01,
                    low=price * 0.99,
                )
            )
    return closes


def make_chronos_eval(
    live_h1: float | None,
    live_h7: float | None,
    fallback_model: str = "har_rv",
):
    origins = np.arange(375, 425, dtype=int)
    path_1 = ChronosForecastPath(
        CHRONOS3_TINY_MODEL,
        CHRONOS3_TINY_COMPLEXITY,
        1,
        origins,
        np.full(50, 0.0005),
        np.full(50, 0.0005),
        0,
        live_h1,
    )
    path_7 = ChronosForecastPath(
        CHRONOS3_TINY_MODEL,
        CHRONOS3_TINY_COMPLEXITY,
        7,
        origins,
        np.full(50, 0.0035),
        np.full(50, 0.0035),
        0,
        live_h7,
    )
    score_c1 = ModelScore(
        CHRONOS3_TINY_MODEL,
        CHRONOS3_TINY_COMPLEXITY,
        1,
        50,
        0.01,
        0.01,
        0.0,
        1.0,
        0.5,
        0,
    )
    score_h1 = ModelScore("har_rv", 2, 1, 50, 0.03, 0.03, 0.0, 1.0, 0.5, 0)
    score_c7 = ModelScore(
        CHRONOS3_TINY_MODEL,
        CHRONOS3_TINY_COMPLEXITY,
        7,
        50,
        0.01,
        0.01,
        0.0,
        1.0,
        0.5,
        0,
    )
    score_h7 = ModelScore("har_rv", 2, 7, 50, 0.03, 0.03, 0.0, 1.0, 0.5, 0)
    params = {
        "har_rv": HarModel().params(),
        CHRONOS3_TINY_MODEL: chronos_params(
            CHRONOS3_TINY_REVISION, (1.0,) * PREDICTION_STEPS, fallback_model
        ),
    }
    return [
        (
            HorizonResult(1, (score_h1, score_c1), CHRONOS3_TINY_MODEL),
            dict(params),
            path_1,
        ),
        (
            HorizonResult(7, (score_h7, score_c7), CHRONOS3_TINY_MODEL),
            dict(params),
            path_7,
        ),
    ]


def make_fake_backtests() -> list[VarBacktest]:
    v95 = np.array([index % 20 == 0 for index in range(50)], dtype=bool)
    v99 = np.array([index == 25 for index in range(50)], dtype=bool)
    cov_95 = CoverageTest(50, int(v95.sum()), 0.06, 0.1, 0.8, 0.2, 0.7, 0.3, 0.75)
    cov_99 = CoverageTest(50, int(v99.sum()), 0.02, 0.2, 0.6, 0.2, 0.6, 0.4, 0.6)
    return [
        VarBacktest(0.95, (VarEstimate(0.95, 0.05, 0.04, 0.05),), v95, cov_95),
        VarBacktest(0.99, (VarEstimate(0.99, 0.01, 0.06, 0.07),), v99, cov_99),
    ]


def run_stubbed_drafts(series: DailySeries, fake_eval, fake_backtests):
    valid_from = datetime(2026, 12, 16, 0, 0, tzinfo=UTC)
    recorded_runs: list[ModelRunRecord] = []
    recorded_ids: list[UUID] = []

    def fake_store(runs):
        recorded_runs.extend(runs)
        ids = [uuid4() for _ in runs]
        recorded_ids.extend(ids)
        return ids

    with (
        patch.object(forecast_module, "evaluate_series", return_value=fake_eval),
        patch.object(
            forecast_module, "backtest_champion_var", return_value=fake_backtests
        ),
    ):
        drafts = asset_drafts(
            series, valid_from, fake_store, "deadbeef", chronos_loader=lambda: None
        )
    by_target = {draft.target: draft for draft in drafts}
    id_to_run = dict(zip(recorded_ids, recorded_runs, strict=True))
    return by_target, id_to_run


def test_asset_drafts_uses_chronos_live_variance_when_valid():
    series = make_series("BTC", date(2026, 12, 15), 740)
    by_target, id_to_run = run_stubbed_drafts(
        series, make_chronos_eval(0.0009, 0.0064), make_fake_backtests()
    )
    assert by_target["vol_1d"].value == forecast_value(math.sqrt(0.0009))
    assert by_target["vol_7d"].value == forecast_value(math.sqrt(0.0064))
    assert id_to_run[by_target["vol_1d"].model_run_id].model == CHRONOS3_TINY_MODEL
    assert id_to_run[by_target["vol_1d"].model_run_id].champion is True
    assert id_to_run[by_target["vol_7d"].model_run_id].model == CHRONOS3_TINY_MODEL
    expected_var = f"fhs_aci_{CHRONOS3_TINY_MODEL}"
    for target in ("var_95_1d", "es_95_1d", "var_99_1d", "es_99_1d"):
        assert id_to_run[by_target[target].model_run_id].model == expected_var


@pytest.mark.parametrize("bad_live", [None, float("nan"), 0.0, -0.01])
def test_asset_drafts_fallback_links_vol_and_var_to_non_champion_fallback_rows(
    bad_live,
):
    series = make_series("BTC", date(2026, 12, 15), 740, seed=82)
    fake_backtests = make_fake_backtests()
    by_target, id_to_run = run_stubbed_drafts(
        series, make_chronos_eval(bad_live, bad_live), fake_backtests
    )

    har_1 = HarModel().forecast(series, 1)
    har_7 = HarModel().forecast(series, 7)
    assert by_target["vol_1d"].value == forecast_value(math.sqrt(har_1))
    assert by_target["vol_7d"].value == forecast_value(math.sqrt(har_7))

    for target, horizon in (("vol_1d", 1), ("vol_7d", 7)):
        run = id_to_run[by_target[target].model_run_id]
        assert (
            run.task == TASK and run.model == "har_rv" and run.horizon_days == horizon
        )
        assert run.champion is False
        assert run.params["fallback_from"] == CHRONOS3_TINY_MODEL
        assert run.params["fallback_reason"] == ModelError.__name__

    residuals = ewma_standardized_residuals(series.returns)
    for backtest, tag in ((fake_backtests[0], "95"), (fake_backtests[1], "99")):
        alpha = next_alpha(backtest.violations, backtest.level)
        expected = estimate_var(residuals, har_1, backtest.level, alpha)
        assert by_target[f"var_{tag}_1d"].value == forecast_value(
            expected.value_at_risk
        )
        assert by_target[f"es_{tag}_1d"].value == forecast_value(
            expected.expected_shortfall
        )
        var_run = id_to_run[by_target[f"var_{tag}_1d"].model_run_id]
        assert (
            by_target[f"es_{tag}_1d"].model_run_id
            == by_target[f"var_{tag}_1d"].model_run_id
        )
        assert var_run.task == VAR_TASK and var_run.model == "fhs_aci_har_rv"
        assert var_run.champion is False
        assert var_run.params["fallback_from"] == f"fhs_aci_{CHRONOS3_TINY_MODEL}"
        assert var_run.params["fallback_reason"] == ModelError.__name__
        assert var_run.params["level"] == backtest.level


def test_asset_drafts_h7_only_fallback_keeps_h1_and_var_on_chronos():
    series = make_series("ETH", date(2026, 12, 15), 740, seed=83)
    by_target, id_to_run = run_stubbed_drafts(
        series, make_chronos_eval(0.0009, None), make_fake_backtests()
    )
    assert id_to_run[by_target["vol_1d"].model_run_id].model == CHRONOS3_TINY_MODEL
    assert id_to_run[by_target["vol_1d"].model_run_id].champion is True
    assert (
        id_to_run[by_target["var_95_1d"].model_run_id].model
        == f"fhs_aci_{CHRONOS3_TINY_MODEL}"
    )
    assert id_to_run[by_target["var_95_1d"].model_run_id].champion is True
    vol_7_run = id_to_run[by_target["vol_7d"].model_run_id]
    assert vol_7_run.model == "har_rv" and vol_7_run.champion is False
    assert vol_7_run.params["fallback_from"] == CHRONOS3_TINY_MODEL


def test_asset_drafts_falls_back_to_ewma_when_configured_fallback_raises_model_error():
    series = make_series("BTC", date(2026, 12, 15), 740, seed=84)
    fake_backtests = make_fake_backtests()

    class BrokenHar:
        name = "har_rv"
        complexity = 2

        def params(self) -> dict[str, object]:
            return {}

        def forecast(self, history: DailySeries, horizon: int) -> float:
            raise ModelError("har failed")

    with patch.object(drafts_module, "champion_model", return_value=BrokenHar()):
        by_target, id_to_run = run_stubbed_drafts(
            series, make_chronos_eval(None, None), fake_backtests
        )

    assert by_target["vol_1d"].value == forecast_value(
        math.sqrt(EwmaModel().forecast(series, 1))
    )
    assert by_target["vol_7d"].value == forecast_value(
        math.sqrt(EwmaModel().forecast(series, 7))
    )
    assert id_to_run[by_target["vol_1d"].model_run_id].model == "ewma"
    assert id_to_run[by_target["vol_1d"].model_run_id].champion is False
    assert id_to_run[by_target["vol_7d"].model_run_id].model == "ewma"
    assert id_to_run[by_target["var_95_1d"].model_run_id].model == "fhs_aci_ewma"
    assert id_to_run[by_target["var_99_1d"].model_run_id].model == "fhs_aci_ewma"

    unknown_target, unknown_map = run_stubbed_drafts(
        series, make_chronos_eval(None, None, "unknown_model"), fake_backtests
    )
    assert unknown_map[unknown_target["vol_1d"].model_run_id].model == "ewma"
    assert unknown_map[unknown_target["var_95_1d"].model_run_id].model == "fhs_aci_ewma"


def test_asset_drafts_falls_back_when_chronos_live_variance_exceeds_forecast_limit():
    series = make_series("BTC", date(2026, 12, 15), 740, seed=85)
    by_target, id_to_run = run_stubbed_drafts(
        series, make_chronos_eval(1e13, 1e13), make_fake_backtests()
    )
    assert id_to_run[by_target["vol_1d"].model_run_id].model == "har_rv"
    assert id_to_run[by_target["vol_1d"].model_run_id].champion is False
    assert id_to_run[by_target["vol_7d"].model_run_id].model == "har_rv"
    assert id_to_run[by_target["var_95_1d"].model_run_id].model == "fhs_aci_har_rv"


def test_asset_drafts_runs_classical_models_and_records_load_failure():
    valid_from = datetime(2026, 12, 16, 0, 0, tzinfo=UTC)
    series = make_series("SOL", date(2026, 12, 15), 740, seed=86)
    recorded_runs: list[ModelRunRecord] = []

    def fake_store(runs):
        recorded_runs.extend(runs)
        return [uuid4() for _ in runs]

    def failing_loader():
        raise ModelError("chronos3_tiny_zs weights not found in local cache")

    def fast_eval(
        current, chronos_loader=None, chronos_revision=CHRONOS3_TINY_REVISION
    ):
        return evaluate_series(
            current,
            models=lambda: [EwmaModel(), HarModel()],
            chronos_loader=chronos_loader,
            chronos_revision=chronos_revision,
        )

    with patch.object(forecast_module, "evaluate_series", side_effect=fast_eval):
        drafts = asset_drafts(
            series,
            valid_from,
            fake_store,
            "deadbeef",
            chronos_loader=failing_loader,
            chronos_revision=CHRONOS3_TINY_REVISION,
        )

    assert len(drafts) == 6
    vol_runs = [run for run in recorded_runs if run.task == TASK]
    assert len(vol_runs) == 4
    assert all(run.model != CHRONOS3_TINY_MODEL for run in vol_runs)
    for run in vol_runs:
        assert run.params["chronos_evaluated"] is False
        assert run.params["chronos_load_failed"] is True
        assert run.params["chronos_revision"] == CHRONOS3_TINY_REVISION


def _noop_true(*_args) -> bool:
    return True


def _noop_none(*_args):
    return None


@dataclass
class FakeForecastStore:
    assets: list[str]
    existing: set[tuple[str, datetime]] = field(default_factory=set)
    closes_by_asset: dict[str, list[HourlyClose]] = field(default_factory=dict)
    fail_on_assets: bool = False
    fail_on_append: set[str] = field(default_factory=set)
    appended: list[ForecastDraft] = field(default_factory=list)
    inserted_runs: list[ModelRunRecord] = field(default_factory=list)

    has_correlation_snapshot = _noop_true
    latest_covariance_champion = _noop_none
    insert_correlation_snapshot = _noop_true
    has_regime_snapshot = _noop_true
    latest_regime_champion = _noop_none
    insert_regime_snapshot = _noop_true
    latest_anomaly_run = _noop_none

    def latest_hour(self, asset: str) -> datetime | None:
        closes = self.closes_by_asset.get(asset, [])
        return closes[-1].hour_start if closes else None

    def insert_bars(self, bars) -> int:
        return len(bars)

    def hourly_closes(self, asset: str) -> list[HourlyClose]:
        return list(self.closes_by_asset.get(asset, []))

    def insert_model_runs(self, runs) -> list[UUID]:
        self.inserted_runs.extend(runs)
        return [uuid4() for _ in runs]

    def forecast_assets(self) -> list[str]:
        if self.fail_on_assets:
            raise RuntimeError("store exploded")
        return list(self.assets)

    def has_forecast(self, asset: str, valid_from: datetime) -> bool:
        return (asset, valid_from) in self.existing

    def append_forecasts(self, drafts, now) -> list[object]:
        if drafts and drafts[0].asset in self.fail_on_append:
            raise RuntimeError("append exploded")
        self.appended.extend(drafts)
        return list(drafts)

    def insert_market_anomalies(self, drafts) -> int:
        return len(drafts)


class EmptyKlineSource:
    def fetch(self, symbol: str, start_milliseconds: int, limit: int) -> list[object]:
        return []


class SpyChronosLoader:
    def __init__(self) -> None:
        self.load_calls = 0
        self.close_calls = 0

    def __call__(self):
        self.load_calls += 1
        raise ModelError("simulated load error")

    def close(self) -> None:
        self.close_calls += 1


def test_run_daily_skips_loader_when_no_core_assets_and_closes_on_exceptions():
    now_value = datetime(2026, 12, 16, 0, 10, tzinfo=UTC)
    valid_from = datetime(2026, 12, 16, 0, 0, tzinfo=UTC)
    yesterday = date(2026, 12, 15)

    short_closes = make_hourly_closes(yesterday, SHORT_HISTORY_MIN_DAYS + 10)
    full_closes = make_hourly_closes(yesterday, required_days(HORIZONS))

    def call_daily(store, loader):
        return run_daily(
            store,
            EmptyKlineSource(),
            lambda: now_value,
            "c1",
            pause=lambda _: None,
            chronos_loader=loader,
            chronos_revision=CHRONOS3_TINY_REVISION,
        )

    store_no_core = FakeForecastStore(
        assets=["USDT", "DONE", "SHORT"],
        existing={("DONE", valid_from)},
        closes_by_asset={"SHORT": short_closes},
    )
    loader_no_core = SpyChronosLoader()
    with patch.object(forecast_module, "backfill_asset"):
        report = call_daily(store_no_core, loader_no_core)
    assert report.written == ("SHORT",)
    assert loader_no_core.load_calls == 0 and loader_no_core.close_calls == 1

    store_asset_error = FakeForecastStore(
        assets=["BOOM", "OKCOIN"],
        closes_by_asset={"BOOM": full_closes, "OKCOIN": full_closes},
        fail_on_append={"BOOM"},
    )
    loader_asset_error = SpyChronosLoader()

    def fake_drafts(
        series, day_start, run_store, commit, chronos_loader=None, chronos_revision=None
    ):
        if series.asset == "BOOM":
            raise RuntimeError("unexpected per-asset crash")
        return [
            ForecastDraft(
                asset=series.asset,
                target="vol_1d",
                value=forecast_value(0.03),
                model_run_id=uuid4(),
                valid_from=day_start,
                valid_to=day_start + DAY,
            )
        ]

    with (
        patch.object(forecast_module, "backfill_asset"),
        patch.object(forecast_module, "asset_drafts", side_effect=fake_drafts),
    ):
        report_err = call_daily(store_asset_error, loader_asset_error)
    assert report_err.failed == ("BOOM",) and report_err.written == ("OKCOIN",)
    assert loader_asset_error.close_calls == 1

    store_top_error = FakeForecastStore(assets=[], fail_on_assets=True)
    loader_top_error = SpyChronosLoader()
    with pytest.raises(RuntimeError, match="store exploded"):
        call_daily(store_top_error, loader_top_error)
    assert loader_top_error.close_calls == 1


def test_cached_chronos_loader_loads_once_caches_failure_and_closes():
    created: list[object] = []

    class DummyPredictor:
        closed = False

        def predict_log_rv_medians(self, contexts):
            return np.empty((0, PREDICTION_STEPS))

        def close(self) -> None:
            self.closed = True

    def factory() -> DummyPredictor:
        created.append(DummyPredictor())
        return created[-1]

    loader = CachedChronosLoader(factory)
    assert loader.loaded is False
    first = loader()
    assert loader() is first and len(created) == 1 and loader.loaded is True
    loader.close()
    assert first.closed is True and loader.loaded is False

    attempts = 0

    def failing_factory() -> DummyPredictor:
        nonlocal attempts
        attempts += 1
        raise OSError("disk unavailable")

    failing = CachedChronosLoader(failing_factory)
    for _ in range(2):
        with pytest.raises(ModelError, match="OSError"):
            failing()
    assert attempts == 1 and failing.loaded is False
    failing.close()

    assert chronos_loader_from_settings(FoundationSettings(enabled=False)) is None
    assert isinstance(
        chronos_loader_from_settings(FoundationSettings(enabled=True)),
        CachedChronosLoader,
    )


def test_run_once_rejects_invalid_chronos_threads_without_connecting_to_db(monkeypatch):
    with pytest.raises(ModelError, match="ML_CHRONOS_THREADS"):
        FoundationSettings.from_environment({"ML_CHRONOS_THREADS": "²"})

    now_value = datetime(2026, 12, 16, 0, 10, tzinfo=UTC)
    for bad_threads in ("0", "²"):
        monkeypatch.setenv("ML_CHRONOS_THREADS", bad_threads)
        with patch.object(PostgresHistoryStore, "connect") as mock_connect:
            assert forecast_module._run_once(lambda: now_value) == EXIT_ABORTED
        mock_connect.assert_not_called()

    monkeypatch.setenv("ML_CHRONOS_THREADS", "4")
    monkeypatch.setenv("ML_CHRONOS_ENABLED", "false")
    seen_loaders: list[object] = []

    class DummyStore:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    dummy_store = DummyStore()

    def spy_run_daily(
        store, source, now, commit, chronos_loader=None, chronos_revision=None
    ):
        seen_loaders.append(chronos_loader)
        return forecast_module.DailyReport(
            datetime(2026, 12, 16, 0, 0, tzinfo=UTC), (), (), ()
        )

    with (
        patch.object(PostgresHistoryStore, "connect", return_value=dummy_store),
        patch.object(forecast_module, "run_daily", side_effect=spy_run_daily),
    ):
        assert forecast_module._run_once(lambda: now_value) == EXIT_OK
    assert seen_loaders == [None] and dummy_store.closed is True
