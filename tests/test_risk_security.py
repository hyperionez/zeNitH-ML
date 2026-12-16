import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import patch

import httpx
import numpy as np
import pytest

from ml_worker.risk import __main__ as history_cli
from ml_worker.risk import evaluate as evaluate_cli
from ml_worker.risk.evaluation import (
    ForecastPath,
    diebold_mariano,
    score_paths,
    walk_forward,
)
from ml_worker.risk.history import (
    BINANCE_BASE_URL,
    HOUR,
    KLINE_LIMIT,
    MAX_RATE_LIMIT_RETRIES,
    MAX_RESPONSE_BYTES,
    MAX_RETRY_AFTER_SECONDS,
    BinanceKlineSource,
    HistoryError,
    HourlyBar,
    backfill_asset,
    create_http_client,
    parse_klines,
    validate_asset,
)
from ml_worker.risk.models import BoostingModel, EwmaModel, HarModel
from ml_worker.risk.series import DailySeries, HourlyClose, daily_series
from ml_worker.risk.store import (
    HistoryStoreError,
    ModelRunRecord,
    PostgresHistoryStore,
)


def make_kline_row(
    hour_start: datetime,
    open_p: str = "100.0",
    high_p: str = "105.0",
    low_p: str = "95.0",
    close_p: str = "102.0",
    volume: str = "50.0",
    close_time: int | None = None,
) -> list[object]:
    open_ms = int(hour_start.timestamp() * 1000)
    end_ms = open_ms + 3_599_999 if close_time is None else close_time
    return [open_ms, open_p, high_p, low_p, close_p, volume, end_ms]


def make_synthetic_daily_series(days_count: int = 800, seed: int = 42) -> DailySeries:
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, tzinfo=UTC).date()
    days = tuple(start + timedelta(days=offset) for offset in range(days_count))
    returns = rng.normal(0.0, 0.02, size=days_count)
    realized = np.maximum(rng.gamma(2.0, 0.0002, size=days_count), 1e-6)
    range_var = np.maximum(realized * rng.uniform(0.7, 1.3, size=days_count), 1e-6)
    return DailySeries("AAA", days, returns, realized, range_var)


def test_validate_asset_rejects_malicious_inputs_and_stablecoins() -> None:
    malicious = [
        "",
        "   ",
        "btc/usdt",
        "BTC'; DROP TABLE price_history_1h; --",
        "../BTC",
        "BTC&limit=1",
        "BTC\r\nX-Injected: 1",
        "BTC\x00",
        "A" * 21,
        "ВТС",
        "BTC-USD",
        "BTC_PERP",
        "USDT",
        "usdt",
        " USDC ",
        "FDUSD",
        "DAI",
        "TUSD",
        "BUSD",
    ]
    for bad in malicious:
        with pytest.raises(HistoryError):
            validate_asset(bad)
    assert validate_asset(" btc ") == "BTC"
    assert validate_asset("1000PEPE") == "1000PEPE"


def test_http_client_and_cli_block_redirects_proxy_env_and_base_url_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("BINANCE_BASE_URL", "https://evil.example")
    monkeypatch.setenv("ML_BINANCE_BASE_URL", "https://evil.example")

    client = create_http_client()
    try:
        assert client.follow_redirects is False
        assert client._trust_env is False
    finally:
        client.close()

    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, json=[])

    class FakeStore:
        def latest_hour(self, asset: str) -> datetime | None:
            return None

        def insert_bars(self, bars: object) -> int:
            return 0

        def close(self) -> None:
            return None

    with (
        patch.object(
            history_cli,
            "create_http_client",
            return_value=httpx.Client(
                transport=httpx.MockTransport(handler),
                follow_redirects=False,
                trust_env=False,
            ),
        ),
        patch.object(
            history_cli.PostgresHistoryStore,
            "connect",
            return_value=FakeStore(),
        ),
    ):
        exit_code = history_cli.main(["--asset", "BTC"])

    assert exit_code == 0
    assert len(requested_urls) == 1
    assert requested_urls[0].startswith(f"{BINANCE_BASE_URL}/api/v3/klines?")
    assert "evil.example" not in requested_urls[0]


def test_binance_source_rejects_redirects_oversized_body_bad_json_and_429_exhaustion() -> None:
    for status in (301, 302, 307, 308):
        transport = httpx.MockTransport(
            lambda _req, code=status: httpx.Response(
                code, headers={"location": "https://evil.example/steal"}
            )
        )
        with httpx.Client(transport=transport, follow_redirects=False) as client:
            source = BinanceKlineSource(client, sleep=lambda _s: None)
            with pytest.raises(HistoryError, match=f"HTTP {status}"):
                source.fetch("BTCUSDT", 0, 10)

    oversized_header = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            headers={"content-length": str(MAX_RESPONSE_BYTES + 1)},
            content=b"[]",
        )
    )
    with httpx.Client(transport=oversized_header, follow_redirects=False) as client:
        source = BinanceKlineSource(client, sleep=lambda _s: None)
        with pytest.raises(HistoryError, match="too large"):
            source.fetch("BTCUSDT", 0, 10)

    oversized_stream = httpx.MockTransport(
        lambda _req: httpx.Response(200, content=b"[" + b" " * (MAX_RESPONSE_BYTES + 16) + b"]")
    )
    with httpx.Client(transport=oversized_stream, follow_redirects=False) as client:
        source = BinanceKlineSource(client, sleep=lambda _s: None)
        with pytest.raises(HistoryError, match="too large"):
            source.fetch("BTCUSDT", 0, 10)

    for bad_body in (b"not-json", b'{"code": -1}', b"123", b'"text"', b"null"):
        transport = httpx.MockTransport(
            lambda _req, payload=bad_body: httpx.Response(200, content=payload)
        )
        with httpx.Client(transport=transport, follow_redirects=False) as client:
            source = BinanceKlineSource(client, sleep=lambda _s: None)
            with pytest.raises(HistoryError):
                source.fetch("BTCUSDT", 0, 10)

    sleeps: list[float] = []
    attempts = 0

    def always_429(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, headers={"retry-after": "999999"})

    with httpx.Client(transport=httpx.MockTransport(always_429), follow_redirects=False) as client:
        source = BinanceKlineSource(client, sleep=sleeps.append)
        with pytest.raises(HistoryError, match="rate limiting"):
            source.fetch("BTCUSDT", 0, 10)

    assert attempts == MAX_RATE_LIMIT_RETRIES + 1
    assert len(sleeps) == MAX_RATE_LIMIT_RETRIES
    assert all(delay == float(MAX_RETRY_AFTER_SECONDS) for delay in sleeps)


def test_binance_source_handles_unicode_digits_in_retry_after_and_content_length_without_value_error() -> None:
    sleeps: list[float] = []
    calls = 0

    def unicode_retry_after(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers=[(b"retry-after", b"\xb2")])
        return httpx.Response(200, json=[])

    with httpx.Client(
        transport=httpx.MockTransport(unicode_retry_after),
        follow_redirects=False,
    ) as client:
        source = BinanceKlineSource(client, sleep=sleeps.append)
        assert source.fetch("BTCUSDT", 0, 10) == []
        assert sleeps == [60.0]

    unicode_cl = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            headers=[(b"content-length", b"\xb2")],
            content=b"[]",
        )
    )
    with httpx.Client(transport=unicode_cl, follow_redirects=False) as client:
        source = BinanceKlineSource(client, sleep=lambda _s: None)
        assert source.fetch("BTCUSDT", 0, 10) == []

    huge_digits_cl = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            headers={"content-length": "9" * 19},
            content=b"[]",
        )
    )
    with httpx.Client(transport=huge_digits_cl, follow_redirects=False) as client:
        source = BinanceKlineSource(client, sleep=lambda _s: None)
        assert source.fetch("BTCUSDT", 0, 10) == []


def test_parse_klines_rejects_negative_nan_inf_huge_decimals_overflow_time_and_bad_close_time() -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    hour = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)

    bad_rows: list[list[object]] = [
        make_kline_row(hour, open_p="-100.0"),
        make_kline_row(hour, close_p="0"),
        make_kline_row(hour, high_p="NaN"),
        make_kline_row(hour, low_p="Infinity"),
        make_kline_row(hour, volume="-0.1"),
        make_kline_row(hour, volume="NaN"),
        make_kline_row(hour, open_p="100.0", high_p="99.0", low_p="95.0", close_p="98.0"),
        make_kline_row(hour, open_p="100.0", high_p="105.0", low_p="101.0", close_p="102.0"),
        make_kline_row(hour, open_p="1e999999", high_p="1e999999", low_p="1e999999", close_p="1e999999"),
        make_kline_row(hour, open_p="1e-50", high_p="1e-50", low_p="1e-50", close_p="1e-50"),
        make_kline_row(hour, close_time=-1),
        [3_600_000 * 10**12, "100", "105", "95", "102", "50", 3_600_000 * 10**12 + 1],
        [True, "100", "105", "95", "102", "50", 1],
        [int(hour.timestamp() * 1000) + 1, "100", "105", "95", "102", "50", 1],
    ]
    for row in bad_rows:
        with pytest.raises(HistoryError):
            parse_klines("BTC", [row], now)


def test_backfill_asset_rejects_stalled_or_regressing_server_pages() -> None:
    base = datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC)
    full_page = [
        make_kline_row(base + timedelta(hours=offset))
        for offset in range(KLINE_LIMIT)
    ]

    class StalledSource:
        def __init__(self) -> None:
            self.calls = 0

        def fetch(self, symbol: str, start_milliseconds: int, limit: int) -> list[object]:
            self.calls += 1
            return full_page

    class MemoryStore:
        def latest_hour(self, asset: str) -> datetime | None:
            return base + timedelta(hours=KLINE_LIMIT + 50)

        def insert_bars(self, bars: object) -> int:
            return 0

    source = StalledSource()
    with pytest.raises(HistoryError):
        backfill_asset(
            "BTC",
            source,
            MemoryStore(),
            now=lambda: datetime(2026, 6, 1, 0, 0, 0, tzinfo=UTC),
            pause=lambda _s: None,
            max_pages=5,
        )
    assert source.calls == 1


def test_daily_series_rejects_duplicate_hours_and_non_finite_or_invalid_prices() -> None:
    day1 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    day2 = datetime(2026, 1, 2, 0, 0, 0, tzinfo=UTC)
    valid_day1 = [
        HourlyClose(day1 + timedelta(hours=h), 100.0 + h * 0.1, 102.0 + h * 0.1, 99.0 + h * 0.1)
        for h in range(24)
    ]
    duplicate_day2 = [
        HourlyClose(day2, 103.0, 104.0, 102.0)
        for _ in range(24)
    ]
    dup_series = daily_series("AAA", valid_day1 + duplicate_day2)
    assert len(dup_series) == 0

    poisoned_day2 = [
        HourlyClose(
            day2 + timedelta(hours=h),
            float("nan") if h == 5 else 103.0,
            105.0,
            101.0,
        )
        for h in range(24)
    ]
    poison_series = daily_series("AAA", valid_day1 + poisoned_day2)
    assert np.isfinite(poison_series.returns).all()
    assert np.isfinite(poison_series.realized_variance).all()
    assert np.isfinite(poison_series.range_variance).all()
    assert len(poison_series) == 0

    inverted_range_day2 = [
        HourlyClose(
            day2 + timedelta(hours=h),
            103.0,
            90.0 if h == 3 else 105.0,
            101.0,
        )
        for h in range(24)
    ]
    inverted_series = daily_series("AAA", valid_day1 + inverted_range_day2)
    assert len(inverted_series) == 0

    off_boundary_day2 = [
        HourlyClose(day2 + timedelta(hours=h, minutes=1 if h == 0 else 0), 103.0, 104.0, 102.0)
        for h in range(24)
    ]
    assert len(daily_series("AAA", valid_day1 + off_boundary_day2)) == 0


def test_git_commit_sanitizes_malicious_env_values() -> None:
    bad_values = [
        "",
        "   ",
        "abc; DROP TABLE model_runs;--",
        "abc\ndef",
        "../head",
        "a" * 65,
        "commit with spaces",
        "abc\x00def",
        "commit$()",
    ]
    for bad in bad_values:
        assert evaluate_cli.git_commit({"ML_GIT_COMMIT": bad}) == "local"
    assert evaluate_cli.git_commit({"ML_GIT_COMMIT": "a1b2c3d"}) == "a1b2c3d"
    assert evaluate_cli.git_commit({"ML_GIT_COMMIT": " v0.12.0-rc.1 "}) == "v0.12.0-rc.1"


def test_store_connect_never_leaks_database_password_and_validates_model_runs() -> None:
    secret_dsn = "postgresql://ledger_ml:SUPER_SECRET_DB_PASS_999@127.0.0.1:1/ledger"
    with pytest.raises(HistoryStoreError) as exc_info:
        PostgresHistoryStore.connect(secret_dsn)
    error_text = str(exc_info.value)
    assert "SUPER_SECRET_DB_PASS_999" not in error_text
    assert "ledger_ml" not in error_text

    class FakeCursor:
        def __enter__(self) -> "FakeCursor":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def executemany(self, sql: str, rows: object) -> None:
            raise AssertionError("DB write must not run when record validation fails")

    class FakeConnection:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

    store = PostgresHistoryStore(FakeConnection())

    base_record = ModelRunRecord(
        task="vol",
        model="ewma",
        asset="AAA",
        horizon_days=1,
        params={"lambda": 0.94},
        data_snapshot=b"\x11" * 32,
        git_commit="abc1234",
        metrics={"qlike": 0.4},
        champion=True,
    )

    invalid_records = [
        ModelRunRecord(**{**base_record.__dict__, "params": {"lambda": float("nan")}}),
        ModelRunRecord(**{**base_record.__dict__, "metrics": {"qlike": float("inf")}}),
        ModelRunRecord(**{**base_record.__dict__, "params": {"blob": "x" * 16_372}}),
        ModelRunRecord(**{**base_record.__dict__, "metrics": {"blob": "x" * 65_524}}),
        ModelRunRecord(**{**base_record.__dict__, "params": ["not", "a", "dict"]}),
        ModelRunRecord(**{**base_record.__dict__, "metrics": "not-a-dict"}),
        ModelRunRecord(**{**base_record.__dict__, "data_snapshot": b"\x11" * 16}),
    ]
    for record in invalid_records:
        with pytest.raises(HistoryStoreError):
            store.insert_model_runs([record])


def test_walk_forward_enforces_no_future_leakage_and_rejects_non_finite_or_zero_forecasts() -> None:
    series = make_synthetic_daily_series(days_count=750, seed=11)
    mutated_tail = DailySeries(
        series.asset,
        series.days,
        series.returns.copy(),
        series.realized_variance.copy(),
        series.range_variance.copy(),
    )
    origin = 740
    mutated_tail.returns[origin:] = 9.9
    mutated_tail.realized_variance[origin:] = 999.0
    mutated_tail.range_variance[origin:] = 999.0

    for model_factory in (EwmaModel, HarModel):
        f1 = model_factory().forecast(series.head(origin), horizon=1)
        f2 = model_factory().forecast(mutated_tail.head(origin), horizon=1)
        assert f1 == pytest.approx(f2)
        f7_1 = model_factory().forecast(series.head(origin), horizon=7)
        f7_2 = model_factory().forecast(mutated_tail.head(origin), horizon=7)
        assert f7_1 == pytest.approx(f7_2)

    b1 = BoostingModel().forecast(series.head(origin), horizon=7)
    b2 = BoostingModel().forecast(mutated_tail.head(origin), horizon=7)
    assert b1 == pytest.approx(b2)

    class PoisonModel:
        name = "poison"
        complexity = 9

        def params(self) -> dict[str, object]:
            return {}

        def forecast(self, history: DailySeries, horizon: int) -> float:
            return float("nan") if len(history) % 2 == 0 else 0.0

    path = walk_forward(PoisonModel(), series, horizon=1, test_days=20)
    assert len(path.forecasts) == 0
    assert path.failed == 20


def test_diebold_mariano_and_champion_selection_resist_short_samples_and_nan_hijack() -> None:
    assert diebold_mariano(np.array([]), np.array([]), horizon=1) == (0.0, 1.0)
    assert diebold_mariano(np.array([0.1]), np.array([0.2]), horizon=1) == (0.0, 1.0)
    assert diebold_mariano(np.array([0.1, 0.2]), np.array([0.1]), horizon=1) == (0.0, 1.0)
    assert diebold_mariano(np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.2, 0.3]), horizon=0) == (
        0.0,
        1.0,
    )
    assert diebold_mariano(
        np.array([0.1, float("nan"), 0.3, 0.4]),
        np.array([0.2, 0.2, 0.2, 0.2]),
        horizon=1,
    ) == (0.0, 1.0)
    stat, p_val = diebold_mariano(
        np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.3, 0.4]), horizon=7
    )
    assert np.isfinite(stat) and np.isfinite(p_val)
    assert p_val == 1.0

    origins = np.arange(400, 450)
    realized = np.full(50, 0.01)
    baseline = ForecastPath("ewma", 0, 1, origins, np.full(50, 0.012), realized, 0)
    high_fail = ForecastPath("bad_complex", 3, 1, origins[:45], np.full(45, 0.01), realized[:45], 5)
    result = score_paths([baseline, high_fail])
    assert result.champion == "ewma"
    assert [s.model for s in result.scores] == ["ewma"]
