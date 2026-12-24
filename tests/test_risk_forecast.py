import json
import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import numpy as np
import pytest

from ml_worker.risk import forecast as forecast_module
from ml_worker.risk.evaluate import TASK, VAR_TASK
from ml_worker.risk.evaluation import (
    HORIZONS,
    ForecastPath,
    HorizonResult,
    ModelScore,
    required_days,
)
from ml_worker.risk.forecast import (
    DAY,
    EXIT_ASSET_FAILED,
    EXIT_OK,
    FAILURE_RETRY_SECONDS,
    MAX_FORECAST_VALUE,
    MAX_SLEEP_SECONDS,
    SHORT_HISTORY_MIN_DAYS,
    SHORT_HISTORY_MODEL,
    SHORT_HISTORY_VAR_MODEL,
    ForecastError,
    asset_drafts,
    champion_model,
    forecast_day,
    forecast_value,
    next_run_at,
    run_daily,
    run_forever,
    short_history_drafts,
)
from ml_worker.risk.forecast_hash import (
    FORECAST_HASH_VERSION_V1,
    GENESIS,
    ForecastRecord,
    canonical_forecast_payload,
    chain_hash,
    leaf_hash,
)
from ml_worker.risk.history import HistoryError
from ml_worker.risk.models import EwmaModel
from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries, HourlyClose
from ml_worker.risk.store import (
    ForecastDraft,
    HistoryStoreError,
    ModelRunRecord,
    _forecast_rows,
)
from ml_worker.risk.var import (
    CoverageTest,
    VarBacktest,
    VarEstimate,
    estimate_var,
    ewma_standardized_residuals,
    next_alpha,
)

STREAM1_VECTOR_PATH = (
    Path(__file__).resolve().parents[2]
    / "portofolio-be"
    / "spec"
    / "test-vectors"
    / "stream1-v1.json"
)


def make_daily_series(
    asset: str,
    end_day: date,
    length: int,
    seed: int = 41,
) -> DailySeries:
    rng = np.random.default_rng(seed)
    start_day = end_day - timedelta(days=length - 1)
    days = tuple(start_day + timedelta(days=offset) for offset in range(length))
    returns = rng.normal(0.0, 0.025, size=length)
    realized = np.maximum(returns**2 * 1.1, VARIANCE_FLOOR)
    ranges = np.maximum(realized * 0.9, VARIANCE_FLOOR)
    return DailySeries(asset, days, returns, realized, ranges)


def make_hourly_closes(end_day: date, day_count: int, start_price: float = 100.0) -> list[HourlyClose]:
    rng = np.random.default_rng(19)
    first_day = end_day - timedelta(days=day_count)
    price = start_price
    closes: list[HourlyClose] = []
    for day_offset in range(day_count + 1):
        current = first_day + timedelta(days=day_offset)
        day_start = datetime(current.year, current.month, current.day, 0, 0, tzinfo=UTC)
        for hour in range(24):
            price = max(1.0, price * math.exp(float(rng.normal(0.0, 0.005))))
            closes.append(
                HourlyClose(
                    hour_start=day_start + timedelta(hours=hour),
                    close=price,
                    high=price * 1.01,
                    low=price * 0.99,
                )
            )
    return closes


def test_forecast_day_converts_timezones_and_rejects_naive():
    utc_moment = datetime(2026, 12, 16, 15, 45, 12, 999, tzinfo=UTC)
    assert forecast_day(utc_moment) == datetime(2026, 12, 16, 0, 0, tzinfo=UTC)

    jakarta = timezone(timedelta(hours=7))
    crossed = datetime(2026, 12, 17, 2, 30, tzinfo=jakarta)
    assert forecast_day(crossed) == datetime(2026, 12, 16, 0, 0, tzinfo=UTC)

    with pytest.raises(ForecastError, match="timezone"):
        forecast_day(datetime(2026, 12, 16, 0, 10))


def test_next_run_at_before_at_and_after_0010_and_across_timezone():
    before = datetime(2026, 12, 16, 0, 9, 59, tzinfo=UTC)
    assert next_run_at(before) == datetime(2026, 12, 16, 0, 10, tzinfo=UTC)

    exact = datetime(2026, 12, 16, 0, 10, 0, tzinfo=UTC)
    assert next_run_at(exact) == datetime(2026, 12, 17, 0, 10, tzinfo=UTC)

    after = datetime(2026, 12, 16, 14, 0, 0, tzinfo=UTC)
    assert next_run_at(after) == datetime(2026, 12, 17, 0, 10, tzinfo=UTC)

    plus_seven = timezone(timedelta(hours=7))
    local_before = datetime(2026, 12, 16, 7, 5, tzinfo=plus_seven)
    assert next_run_at(local_before) == datetime(2026, 12, 16, 0, 10, tzinfo=UTC)


def test_forecast_value_rounds_half_even_normalizes_zero_and_rejects_invalid():
    assert forecast_value(0.0) == Decimal("0.000000000000")
    assert not forecast_value(0.0).is_signed()
    assert forecast_value(0.03125) == Decimal("0.031250000000")
    assert forecast_value(1.2345678901235e-4) == Decimal("0.000123456789")
    assert forecast_value(999_999.9999999999) == Decimal("999999.999999999900")

    negative_zero = forecast_value(-0.0)
    assert negative_zero == Decimal("0.000000000000")
    assert not negative_zero.is_signed()
    record = ForecastRecord(
        seq=1,
        forecast_id=uuid4(),
        created_at=datetime(2026, 12, 16, 0, 10, tzinfo=UTC),
        model_run_id=uuid4(),
        asset="BTC",
        target="var_95_1d",
        value=negative_zero,
        valid_from=datetime(2026, 12, 16, 0, 0, tzinfo=UTC),
        valid_to=datetime(2026, 12, 17, 0, 0, tzinfo=UTC),
    )
    payload = canonical_forecast_payload(record)
    assert json.loads(payload)["value"] == "0.000000000000"

    for bad in (-0.001, -1e-12, float("nan"), float("inf"), float("-inf"), float(MAX_FORECAST_VALUE), 999_999.9999999999999):
        with pytest.raises(ForecastError):
            forecast_value(bad)


def test_champion_model_resolves_known_and_rejects_unknown():
    assert champion_model("ewma").name == "ewma"
    assert champion_model("garch11_t").name == "garch11_t"
    assert champion_model("har_rv").name == "har_rv"
    assert champion_model("lightgbm_har").name == "lightgbm_har"
    with pytest.raises(ForecastError, match="unknown champion"):
        champion_model("random_walk")


def test_asset_drafts_rejects_incomplete_yesterday_and_mismatched_run_ids():
    valid_from = datetime(2026, 12, 16, 0, 0, tzinfo=UTC)
    stale_series = make_daily_series("BTC", date(2026, 12, 14), 100)
    with pytest.raises(ForecastError, match="yesterday is not a complete day"):
        asset_drafts(stale_series, valid_from, lambda runs: [uuid4() for _ in runs], "abc123")

    empty_series = DailySeries(
        "BTC",
        (),
        np.array([], dtype=float),
        np.array([], dtype=float),
        np.array([], dtype=float),
    )
    with pytest.raises(ForecastError, match="yesterday is not a complete day"):
        asset_drafts(empty_series, valid_from, lambda runs: [uuid4() for _ in runs], "abc123")

    ready_series = make_daily_series("BTC", date(2026, 12, 15), 320)
    fake_score_1 = ModelScore("ewma", 0, 1, 10, 0.01, 0.01, 0.0, 1.0, 0.5, 0)
    fake_score_7 = ModelScore("ewma", 0, 7, 10, 0.01, 0.01, 0.0, 1.0, 0.5, 0)
    origins = np.arange(300, 310, dtype=int)
    fake_path_1 = ForecastPath("ewma", 0, 1, origins, np.full(10, 0.0004), np.full(10, 0.0004), 0)
    fake_path_7 = ForecastPath("ewma", 0, 7, origins, np.full(10, 0.0028), np.full(10, 0.0028), 0)
    fake_eval = [
        (HorizonResult(1, (fake_score_1,), "ewma"), {"ewma": {}}, fake_path_1),
        (HorizonResult(7, (fake_score_7,), "ewma"), {"ewma": {}}, fake_path_7),
    ]
    cov_95 = CoverageTest(10, 1, 0.1, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5)
    cov_99 = CoverageTest(10, 0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5)
    fake_backtests = [
        VarBacktest(0.95, (VarEstimate(0.95, 0.05, 0.04, 0.05),), np.array([False] * 9 + [True]), cov_95),
        VarBacktest(0.99, (VarEstimate(0.99, 0.01, 0.06, 0.07),), np.array([False] * 10), cov_99),
    ]
    with (
        patch.object(forecast_module, "evaluate_series", return_value=fake_eval),
        patch.object(forecast_module, "backtest_champion_var", return_value=fake_backtests),
    ):
        with pytest.raises(ForecastError, match="do not match"):
            asset_drafts(ready_series, valid_from, lambda runs: [uuid4()], "abc123")


def test_asset_drafts_produces_six_targets_with_matching_run_ids_and_values():
    valid_from = datetime(2026, 12, 16, 0, 0, tzinfo=UTC)
    series = make_daily_series("ETH", date(2026, 12, 15), 340, seed=77)
    score_ewma_1 = ModelScore("ewma", 0, 1, 50, 0.01, 0.01, 0.0, 1.0, 0.5, 0)
    score_har_1 = ModelScore("har_rv", 2, 1, 50, 0.02, 0.02, 0.0, 1.0, 0.5, 0)
    score_ewma_7 = ModelScore("ewma", 0, 7, 50, 0.01, 0.01, 0.0, 1.0, 0.5, 0)
    score_har_7 = ModelScore("har_rv", 2, 7, 50, 0.02, 0.02, 0.0, 1.0, 0.5, 0)
    origins = np.arange(290, 340, dtype=int)
    path_1 = ForecastPath("ewma", 0, 1, origins, np.full(50, 0.0005), np.full(50, 0.0005), 0)
    path_7 = ForecastPath("ewma", 0, 7, origins, np.full(50, 0.0035), np.full(50, 0.0035), 0)
    fake_eval = [
        (
            HorizonResult(1, (score_ewma_1, score_har_1), "ewma"),
            {"ewma": {"lambda": 0.94}, "har_rv": {}},
            path_1,
        ),
        (
            HorizonResult(7, (score_ewma_7, score_har_7), "ewma"),
            {"ewma": {"lambda": 0.94}, "har_rv": {}},
            path_7,
        ),
    ]
    violations_95 = np.array([index % 20 == 0 for index in range(50)], dtype=bool)
    violations_99 = np.array([index == 25 for index in range(50)], dtype=bool)
    cov_95 = CoverageTest(50, int(violations_95.sum()), 0.06, 0.1, 0.8, 0.2, 0.7, 0.3, 0.75)
    cov_99 = CoverageTest(50, int(violations_99.sum()), 0.02, 0.2, 0.6, 0.2, 0.6, 0.4, 0.6)
    fake_backtests = [
        VarBacktest(0.95, (VarEstimate(0.95, 0.05, 0.04, 0.05),), violations_95, cov_95),
        VarBacktest(0.99, (VarEstimate(0.99, 0.01, 0.06, 0.07),), violations_99, cov_99),
    ]
    recorded_runs: list[ModelRunRecord] = []
    recorded_ids: list[UUID] = []

    def fake_store(runs):
        recorded_runs.extend(runs)
        ids = [uuid4() for _ in runs]
        recorded_ids.extend(ids)
        return ids

    with (
        patch.object(forecast_module, "evaluate_series", return_value=fake_eval),
        patch.object(forecast_module, "backtest_champion_var", return_value=fake_backtests),
    ):
        drafts = asset_drafts(series, valid_from, fake_store, "deadbeef")

    assert len(drafts) == 6
    by_target = {draft.target: draft for draft in drafts}
    assert set(by_target) == {
        "vol_1d",
        "vol_7d",
        "var_95_1d",
        "es_95_1d",
        "var_99_1d",
        "es_99_1d",
    }

    expected_var_1 = EwmaModel().forecast(series, 1)
    expected_var_7 = EwmaModel().forecast(series, 7)
    assert by_target["vol_1d"].value == forecast_value(math.sqrt(expected_var_1))
    assert by_target["vol_1d"].valid_from == valid_from
    assert by_target["vol_1d"].valid_to == valid_from + DAY
    assert by_target["vol_7d"].value == forecast_value(math.sqrt(expected_var_7))
    assert by_target["vol_7d"].valid_from == valid_from
    assert by_target["vol_7d"].valid_to == valid_from + 7 * DAY

    residuals = ewma_standardized_residuals(series.returns)
    for backtest, tag in ((fake_backtests[0], "95"), (fake_backtests[1], "99")):
        alpha = next_alpha(backtest.violations, backtest.level)
        expected = estimate_var(residuals, expected_var_1, backtest.level, alpha)
        assert by_target[f"var_{tag}_1d"].value == forecast_value(expected.value_at_risk)
        assert by_target[f"es_{tag}_1d"].value == forecast_value(expected.expected_shortfall)
        assert by_target[f"var_{tag}_1d"].valid_to == valid_from + DAY
        assert by_target[f"es_{tag}_1d"].valid_to == valid_from + DAY

    id_to_run = dict(zip(recorded_ids, recorded_runs, strict=True))
    vol_1_run = id_to_run[by_target["vol_1d"].model_run_id]
    assert vol_1_run.task == TASK and vol_1_run.champion and vol_1_run.horizon_days == 1
    vol_7_run = id_to_run[by_target["vol_7d"].model_run_id]
    assert vol_7_run.task == TASK and vol_7_run.champion and vol_7_run.horizon_days == 7
    var_95_run = id_to_run[by_target["var_95_1d"].model_run_id]
    assert var_95_run.task == VAR_TASK and var_95_run.params["level"] == 0.95
    assert by_target["es_95_1d"].model_run_id == by_target["var_95_1d"].model_run_id
    var_99_run = id_to_run[by_target["var_99_1d"].model_run_id]
    assert var_99_run.task == VAR_TASK and var_99_run.params["level"] == 0.99
    assert by_target["es_99_1d"].model_run_id == by_target["var_99_1d"].model_run_id


@dataclass
class FakeForecastStore:
    assets: list[str]
    existing: set[tuple[str, datetime]] = field(default_factory=set)
    closes_by_asset: dict[str, list[HourlyClose]] = field(default_factory=dict)
    fail_on_append: set[str] = field(default_factory=set)
    appended: list[ForecastDraft] = field(default_factory=list)
    inserted_runs: list[ModelRunRecord] = field(default_factory=list)
    backfilled: list[str] = field(default_factory=list)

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
        return list(self.assets)

    def has_forecast(self, asset: str, valid_from: datetime) -> bool:
        return (asset, valid_from) in self.existing

    def append_forecasts(self, drafts, now) -> list[object]:
        if drafts and drafts[0].asset in self.fail_on_append:
            raise HistoryStoreError("simulated db error")
        self.appended.extend(drafts)
        return list(drafts)

    def has_correlation_snapshot(self, as_of_date: date) -> bool:
        return True

    def latest_covariance_champion(self):
        return None

    def insert_correlation_snapshot(self, draft) -> bool:
        return True

    def has_regime_snapshot(self, asset: str, as_of_date: date) -> bool:
        return True

    def latest_regime_champion(self, asset: str):
        return None

    def insert_regime_snapshot(self, draft) -> bool:
        return True

    def latest_anomaly_run(self, asset: str):
        return None

    def insert_market_anomalies(self, drafts) -> int:
        return len(drafts)


class EmptyKlineSource:
    def fetch(self, symbol: str, start_milliseconds: int, limit: int) -> list[object]:
        return []


def test_run_daily_skips_invalid_existing_short_and_isolates_failures():
    now_value = datetime(2026, 12, 16, 0, 10, tzinfo=UTC)
    valid_from = datetime(2026, 12, 16, 0, 0, tzinfo=UTC)
    yesterday = date(2026, 12, 15)
    min_days = required_days(HORIZONS)

    full_closes = make_hourly_closes(yesterday, min_days)
    too_short_closes = make_hourly_closes(yesterday, SHORT_HISTORY_MIN_DAYS - 1)
    mid_history_closes = make_hourly_closes(yesterday, 120)

    store = FakeForecastStore(
        assets=["USDT", "bad$sym", "DONE", "TINY", "MID", "BROKEN", "SOL"],
        existing={("DONE", valid_from)},
        closes_by_asset={
            "TINY": too_short_closes,
            "MID": mid_history_closes,
            "BROKEN": full_closes,
            "SOL": full_closes,
        },
        fail_on_append={"BROKEN"},
    )

    def fake_asset_drafts(series, day_start, run_store, commit):
        run_id = uuid4()
        return [
            ForecastDraft(
                asset=series.asset,
                target="vol_1d",
                value=Decimal("0.030000000000"),
                model_run_id=run_id,
                valid_from=day_start,
                valid_to=day_start + DAY,
            )
        ]

    with (
        patch.object(forecast_module, "backfill_asset") as mock_backfill,
        patch.object(forecast_module, "asset_drafts", side_effect=fake_asset_drafts),
    ):
        report = run_daily(store, EmptyKlineSource(), lambda: now_value, "commit1", pause=lambda _: None)

    assert report.day == valid_from
    assert report.skipped == ("USDT", "bad$sym", "DONE", "TINY")
    assert report.failed == ("BROKEN",)
    assert report.written == ("MID", "SOL")
    assert [draft.asset for draft in store.appended if draft.asset == "SOL"] == ["SOL"]
    mid_targets = {draft.target for draft in store.appended if draft.asset == "MID"}
    assert mid_targets == {"vol_1d", "vol_7d"}
    called_assets = [call.args[0] for call in mock_backfill.call_args_list]
    assert called_assets == ["TINY", "MID", "BROKEN", "SOL"]


def test_short_history_drafts_covers_vol_only_and_var_thresholds():
    valid_from = datetime(2026, 12, 16, 0, 0, tzinfo=UTC)
    yesterday = date(2026, 12, 15)

    too_short = make_daily_series("NEW", yesterday, SHORT_HISTORY_MIN_DAYS - 1)
    with pytest.raises(ForecastError, match="shorter than"):
        short_history_drafts(too_short, valid_from, lambda runs: [uuid4() for _ in runs], "c1")

    recorded_vol_only: list[ModelRunRecord] = []

    def store_vol_only(runs):
        recorded_vol_only.extend(runs)
        return [uuid4() for _ in runs]

    vol_only_series = make_daily_series("MID", yesterday, SHORT_HISTORY_MIN_DAYS)
    vol_only_drafts = short_history_drafts(vol_only_series, valid_from, store_vol_only, "c1")
    assert {draft.target for draft in vol_only_drafts} == {"vol_1d", "vol_7d"}
    assert all(run.model == SHORT_HISTORY_MODEL for run in recorded_vol_only)

    recorded_with_var: list[ModelRunRecord] = []

    def store_with_var(runs):
        recorded_with_var.extend(runs)
        return [uuid4() for _ in runs]

    with_var_series = make_daily_series("MIDVAR", yesterday, 280)
    with_var_drafts = short_history_drafts(with_var_series, valid_from, store_with_var, "c1")
    assert {draft.target for draft in with_var_drafts} == {
        "vol_1d",
        "vol_7d",
        "var_95_1d",
        "es_95_1d",
        "var_99_1d",
        "es_99_1d",
    }
    var_runs = [run for run in recorded_with_var if run.task == VAR_TASK]
    assert len(var_runs) == 2
    assert all(run.model == SHORT_HISTORY_VAR_MODEL for run in var_runs)


def test_run_daily_catches_history_error_and_continues():
    now_value = datetime(2026, 12, 16, 0, 10, tzinfo=UTC)
    valid_from = datetime(2026, 12, 16, 0, 0, tzinfo=UTC)
    yesterday = date(2026, 12, 15)
    full_closes = make_hourly_closes(yesterday, required_days(HORIZONS))
    store = FakeForecastStore(
        assets=["FAILCOIN", "BTC"],
        closes_by_asset={"FAILCOIN": full_closes, "BTC": full_closes},
    )

    def flaky_backfill(asset, source, store_arg, now_arg, pause_arg):
        if asset == "FAILCOIN":
            raise HistoryError("Binance has no FAILCOINUSDT market")

    def fake_asset_drafts(series, day_start, run_store, commit):
        return [
            ForecastDraft(
                asset=series.asset,
                target="vol_1d",
                value=Decimal("0.020000000000"),
                model_run_id=uuid4(),
                valid_from=day_start,
                valid_to=day_start + DAY,
            )
        ]

    with (
        patch.object(forecast_module, "backfill_asset", side_effect=flaky_backfill),
        patch.object(forecast_module, "asset_drafts", side_effect=fake_asset_drafts),
    ):
        report = run_daily(store, EmptyKlineSource(), lambda: now_value, "commit1", pause=lambda _: None)

    assert report.failed == ("FAILCOIN",)
    assert report.written == ("BTC",)
    assert report.skipped == ()


def test_run_forever_retries_in_30_minutes_on_failure_and_waits_for_schedule_on_success():
    current = [datetime(2026, 12, 16, 0, 10, tzinfo=UTC)]
    statuses = iter([EXIT_ASSET_FAILED, EXIT_OK])
    run_times: list[datetime] = []
    sleeps: list[float] = []

    class StopLoop(Exception):
        pass

    def fake_run() -> int:
        run_times.append(current[0])
        try:
            return next(statuses)
        except StopIteration as error:
            raise StopLoop from error

    def fake_sleep(seconds: float) -> None:
        assert seconds <= MAX_SLEEP_SECONDS
        sleeps.append(seconds)
        current[0] = current[0] + timedelta(seconds=seconds)

    with pytest.raises(StopLoop):
        run_forever(lambda: current[0], fake_run, fake_sleep)

    assert run_times == [
        datetime(2026, 12, 16, 0, 10, tzinfo=UTC),
        datetime(2026, 12, 16, 0, 40, tzinfo=UTC),
        datetime(2026, 12, 17, 0, 10, tzinfo=UTC),
    ]
    assert sum(sleeps[:6]) == pytest.approx(FAILURE_RETRY_SECONDS)


def test_run_forever_caps_failure_retry_at_next_scheduled_run():
    current = [datetime(2026, 12, 16, 0, 5, tzinfo=UTC)]
    calls = [0]
    run_times: list[datetime] = []

    class StopLoop(Exception):
        pass

    def fake_run() -> int:
        run_times.append(current[0])
        calls[0] += 1
        if calls[0] == 2:
            raise StopLoop
        return EXIT_ASSET_FAILED

    def fake_sleep(seconds: float) -> None:
        current[0] = current[0] + timedelta(seconds=seconds)

    with pytest.raises(StopLoop):
        run_forever(lambda: current[0], fake_run, fake_sleep)

    assert run_times == [
        datetime(2026, 12, 16, 0, 5, tzinfo=UTC),
        datetime(2026, 12, 16, 0, 10, tzinfo=UTC),
    ]


def test_forecast_rows_chains_from_genesis_and_continues_from_head():
    valid_from = datetime(2026, 12, 16, 0, 0, tzinfo=UTC)
    created_at = datetime(2026, 12, 16, 0, 10, 5, 123456, tzinfo=UTC)
    run_id = uuid4()
    salts = iter([bytes([1]) * 32, bytes([2]) * 32, bytes([3]) * 32])
    drafts = [
        ForecastDraft("BTC", "vol_1d", Decimal("0.030000000000"), run_id, valid_from, valid_from + DAY),
        ForecastDraft("BTC", "var_95_1d", Decimal("0.050000000000"), run_id, valid_from, valid_from + DAY),
    ]

    rows, records = _forecast_rows(drafts, None, created_at, lambda: next(salts))
    assert len(rows) == 2
    assert [record.seq for record in records] == [1, 2]

    expected_prev = GENESIS
    for row, record, expected_salt in zip(rows, records, (bytes([1]) * 32, bytes([2]) * 32), strict=True):
        payload = canonical_forecast_payload(record)
        expected_leaf = leaf_hash(expected_salt, payload)
        expected_chain = chain_hash(expected_prev, expected_leaf)
        assert row[0] == record.seq
        assert row[6] == json.loads(payload)["value"]
        assert row[9] == FORECAST_HASH_VERSION_V1
        assert row[10] == expected_salt
        assert row[11] == expected_leaf
        assert row[12] == expected_chain
        expected_prev = expected_chain

    head = (rows[-1][0], rows[-1][12])
    more_drafts = [
        ForecastDraft("ETH", "vol_1d", Decimal("0.045000000000"), run_id, valid_from, valid_from + DAY),
    ]
    next_rows, next_records = _forecast_rows(more_drafts, head, created_at, lambda: next(salts))
    assert next_records[0].seq == 3
    payload_3 = canonical_forecast_payload(next_records[0])
    leaf_3 = leaf_hash(bytes([3]) * 32, payload_3)
    chain_3 = chain_hash(expected_prev, leaf_3)
    assert next_rows[0][11] == leaf_3
    assert next_rows[0][12] == chain_3


def test_forecast_rows_matches_rust_stream1_test_vector():
    if not STREAM1_VECTOR_PATH.exists():
        pytest.skip("stream1 test vector not present")
    vectors = json.loads(STREAM1_VECTOR_PATH.read_text(encoding="utf-8"))
    head: tuple[int, bytes] | None = None
    for entry in vectors["records"]:
        forecast_data = entry["record"]
        raw_value = forecast_data["value"]
        value = (
            Decimal(raw_value["decimal"])
            if isinstance(raw_value, dict) and "decimal" in raw_value
            else raw_value
        )
        draft = ForecastDraft(
            asset=forecast_data["asset"],
            target=forecast_data["target"],
            value=value,
            model_run_id=UUID(forecast_data["model_run_id"]),
            valid_from=datetime.fromisoformat(forecast_data["valid_from"]),
            valid_to=datetime.fromisoformat(forecast_data["valid_to"]),
        )
        expected_salt = bytes.fromhex(entry["salt"].removeprefix("0x"))
        fixed_id = UUID(forecast_data["forecast_id"])
        created_at = datetime.fromisoformat(forecast_data["created_at"])
        with patch("ml_worker.risk.store.uuid.uuid4", return_value=fixed_id):
            rows, records = _forecast_rows([draft], head, created_at, lambda: expected_salt)
        assert records[0].seq == forecast_data["seq"]
        assert rows[0][11].hex() == entry["leaf_hash"].removeprefix("0x")
        assert rows[0][12].hex() == entry["chain_hash"].removeprefix("0x")
        head = (rows[0][0], rows[0][12])
