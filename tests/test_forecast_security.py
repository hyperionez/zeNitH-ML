import logging
import math
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psycopg
import pytest

from ml_worker.risk import forecast as forecast_module
from ml_worker.risk.forecast import (
    EXIT_ABORTED,
    MAX_FORECAST_VALUE,
    ForecastError,
    asset_drafts,
    forecast_day,
    forecast_value,
    next_run_at,
    run_daily,
)
from ml_worker.risk.forecast_hash import GENESIS, canonical_forecast_payload, chain_hash, leaf_hash
from ml_worker.risk.series import DailySeries, HourlyClose
from ml_worker.risk.store import (
    ForecastDraft,
    HistoryStoreError,
    ModelRunRecord,
    PostgresHistoryStore,
    _forecast_rows,
)


def make_daily_series(last_day: datetime, days_count: int = 750, asset: str = "AAA") -> DailySeries:
    rng = np.random.default_rng(73)
    end_date = last_day.date()
    start_date = end_date - timedelta(days=days_count - 1)
    days = tuple(start_date + timedelta(days=offset) for offset in range(days_count))
    returns = rng.normal(0.0, 0.02, size=days_count)
    realized = np.maximum(rng.gamma(2.0, 0.0002, size=days_count), 1e-6)
    range_var = np.maximum(realized * rng.uniform(0.7, 1.3, size=days_count), 1e-6)
    return DailySeries(asset, days, returns, realized, range_var)


def test_forecast_value_rejects_nan_infinity_negative_and_overflow() -> None:
    rejected = [
        math.nan,
        math.inf,
        -math.inf,
        -0.000000000001,
        -1.0,
        -1e9,
        float(MAX_FORECAST_VALUE),
        float(MAX_FORECAST_VALUE) * 10.0,
    ]
    for bad_value in rejected:
        with pytest.raises(ForecastError):
            forecast_value(bad_value)

    assert forecast_value(0.0) == Decimal("0.000000000000")
    assert forecast_value(0.03125) == Decimal("0.031250000000")


def test_forecast_day_and_next_run_at_reject_naive_datetime() -> None:
    naive = datetime(2026, 12, 16, 0, 5, 0)
    with pytest.raises(ForecastError):
        forecast_day(naive)
    with pytest.raises(ForecastError):
        next_run_at(naive)


def test_run_daily_rejects_malicious_and_stablecoin_assets_before_external_calls() -> None:
    malicious_assets = [
        "",
        "   ",
        "BTC'; DROP TABLE forecasts; --",
        "../BTC",
        "BTC&limit=1",
        "BTC\r\nX-Injected: 1",
        "BTC\x00",
        "A" * 21,
        "ВТС",
        "BTC-USD",
        "BTC_PERP",
        "USDT",
        "USDC",
        "FDUSD",
        "DAI",
        "TUSD",
        "BUSD",
    ]
    touched_assets: list[str] = []

    class GuardedStore:
        def latest_hour(self, asset: str) -> datetime | None:
            touched_assets.append(asset)
            return None

        def insert_bars(self, bars: Sequence[object]) -> int:
            touched_assets.append("insert_bars")
            return 0

        def hourly_closes(self, asset: str) -> list[HourlyClose]:
            touched_assets.append(asset)
            return []

        def insert_model_runs(self, runs: Sequence[ModelRunRecord]) -> list[uuid.UUID]:
            touched_assets.append("insert_model_runs")
            return []

        def forecast_assets(self) -> list[str]:
            return list(malicious_assets)

        def has_forecast(self, asset: str, valid_from: datetime) -> bool:
            touched_assets.append(asset)
            return False

        def append_forecasts(
            self, drafts: Sequence[ForecastDraft], now: Callable[[], datetime]
        ) -> list[object]:
            touched_assets.append("append_forecasts")
            return []

    class GuardedSource:
        def fetch(
            self, asset: str, start: datetime, end: datetime, limit: int
        ) -> list[object]:
            touched_assets.append(f"fetch:{asset}")
            return []

    clock_time = datetime(2026, 12, 16, 0, 15, 0, tzinfo=UTC)
    report = run_daily(GuardedStore(), GuardedSource(), lambda: clock_time, "abc1234")

    assert report.written == ()
    assert report.failed == ()
    assert len(report.skipped) == len(malicious_assets)
    assert touched_assets == []


def test_asset_drafts_blocks_future_data_leakage_and_incomplete_yesterday() -> None:
    valid_from = datetime(2026, 12, 16, 0, 0, 0, tzinfo=UTC)
    stale_series = make_daily_series(datetime(2026, 12, 14, 0, 0, 0, tzinfo=UTC))
    future_series = make_daily_series(datetime(2026, 12, 16, 0, 0, 0, tzinfo=UTC))

    def fail_if_called(_runs: Sequence[ModelRunRecord]) -> list[uuid.UUID]:
        raise AssertionError("run_store must not be called when series boundary is invalid")

    with pytest.raises(ForecastError):
        asset_drafts(stale_series, valid_from, fail_if_called, "abc1234")

    with pytest.raises(ForecastError):
        asset_drafts(future_series, valid_from, fail_if_called, "abc1234")


def test_forecast_rows_chains_from_head_and_rejects_short_salt() -> None:
    run_id = uuid.uuid4()
    valid_from = datetime(2026, 12, 16, 0, 0, 0, tzinfo=UTC)
    valid_to = datetime(2026, 12, 17, 0, 0, 0, tzinfo=UTC)
    created_at = datetime(2026, 12, 16, 0, 10, 1, 123456, tzinfo=UTC)
    drafts = [
        ForecastDraft("AAA", "vol_1d", Decimal("0.025000000000"), run_id, valid_from, valid_to),
        ForecastDraft("AAA", "var_95_1d", Decimal("0.041000000000"), run_id, valid_from, valid_to),
    ]

    salt_counter = iter([bytes([1]) * 32, bytes([2]) * 32])
    rows, records = _forecast_rows(drafts, None, created_at, lambda: next(salt_counter))
    assert len(rows) == 2
    assert rows[0][0] == 1
    assert rows[1][0] == 2
    assert rows[0][10] != rows[1][10]
    first_leaf = leaf_hash(bytes([1]) * 32, canonical_forecast_payload(records[0]))
    first_chain = chain_hash(GENESIS, first_leaf)
    second_leaf = leaf_hash(bytes([2]) * 32, canonical_forecast_payload(records[1]))
    second_chain = chain_hash(first_chain, second_leaf)
    assert rows[0][11] == first_leaf
    assert rows[0][12] == first_chain
    assert rows[1][11] == second_leaf
    assert rows[1][12] == second_chain

    next_salt = iter([bytes([3]) * 32])
    continued_rows, continued_records = _forecast_rows(
        [drafts[0]], (2, second_chain), created_at, lambda: next(next_salt)
    )
    assert continued_rows[0][0] == 3
    third_leaf = leaf_hash(bytes([3]) * 32, canonical_forecast_payload(continued_records[0]))
    assert continued_rows[0][12] == chain_hash(second_chain, third_leaf)

    with pytest.raises(Exception):
        _forecast_rows([drafts[0]], None, created_at, lambda: b"short")


def test_postgres_forecast_store_errors_redact_db_details_and_rollback() -> None:
    secret_detail = "password=hunter2_ml_secret DETAIL: Key (asset)=(SECRET_BALANCE_999)"
    rollbacks = 0

    class FailingCursor:
        def __enter__(self) -> "FailingCursor":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def execute(self, *_args: object) -> None:
            raise psycopg.OperationalError(secret_detail)

        def executemany(self, *_args: object) -> None:
            raise psycopg.OperationalError(secret_detail)

    class FailingConnection:
        def cursor(self) -> FailingCursor:
            return FailingCursor()

        def commit(self) -> None:
            raise AssertionError("commit must not be called on failed query")

        def rollback(self) -> None:
            nonlocal rollbacks
            rollbacks += 1

    store = PostgresHistoryStore(FailingConnection())
    valid_from = datetime(2026, 12, 16, 0, 0, 0, tzinfo=UTC)
    draft = ForecastDraft(
        "AAA",
        "vol_1d",
        Decimal("0.025000000000"),
        uuid.uuid4(),
        valid_from,
        valid_from + timedelta(days=1),
    )

    for action in (
        lambda: store.forecast_assets(),
        lambda: store.has_forecast("AAA", valid_from),
        lambda: store.append_forecasts([draft], lambda: valid_from),
    ):
        with pytest.raises(HistoryStoreError) as raised:
            action()
        message = str(raised.value)
        assert "hunter2_ml_secret" not in message
        assert "SECRET_BALANCE_999" not in message
        assert "DETAIL:" not in message

    assert rollbacks == 3


def test_run_once_does_not_leak_database_url_secret_in_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    secret_url = "postgresql://ledger_ml:hunter2_conn_secret@db:5432/ledger"
    monkeypatch.setenv("ML_DATABASE_URL", secret_url)

    def fail_connect(conninfo: str, **_kwargs: object) -> object:
        raise psycopg.OperationalError(f"failed connecting to {conninfo}")

    with (
        caplog.at_level(logging.ERROR, logger="ml_worker.risk"),
        patch.object(psycopg, "connect", side_effect=fail_connect),
    ):
        exit_code = forecast_module._run_once(lambda: datetime(2026, 12, 16, 0, 10, tzinfo=UTC))

    assert exit_code == EXIT_ABORTED
    combined_logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "hunter2_conn_secret" not in combined_logs
    assert "postgresql://" not in combined_logs


def test_compose_ml_forecast_service_enforces_least_privilege_isolation() -> None:
    compose_path = Path(__file__).resolve().parents[2] / "portofolio-be" / "infra" / "compose.yaml"
    if not compose_path.exists():
        pytest.skip("sibling portofolio-be compose.yaml not present")
    text = compose_path.read_text(encoding="utf-8")
    assert "ml-forecast:" in text
    section = text.split("ml-forecast:", maxsplit=1)[1].split("\nvolumes:", maxsplit=1)[0]
    assert "ports:" not in section
    assert "GEMINI_API_KEY" not in section
    assert "/knowledge" not in section
    assert "ledger_ml" in section
    assert "ml-worker-forecast" in section
    assert "--daemon" in section
