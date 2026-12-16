import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import patch

import httpx
import psycopg
import pytest

from ml_worker.risk import __main__ as history_cli
from ml_worker.risk.history import (
    HOUR,
    HOUR_MILLISECONDS,
    KLINE_LIMIT,
    MAX_RESPONSE_BYTES,
    PAGE_PAUSE_SECONDS,
    BackfillReport,
    BinanceKlineSource,
    HistoryError,
    HourlyBar,
    backfill_asset,
    binance_symbol,
    parse_klines,
    validate_asset,
)
from ml_worker.risk.store import (
    HistoryStoreError,
    ModelRunRecord,
    PostgresHistoryStore,
)


def make_raw_kline(
    hour_start: datetime,
    open_price: str = "100.0",
    high: str = "105.0",
    low: str = "95.0",
    close: str = "102.0",
    volume: str = "12.5",
) -> list[object]:
    open_ms = int(hour_start.timestamp() * 1000)
    close_ms = open_ms + HOUR_MILLISECONDS - 1
    return [open_ms, open_price, high, low, close, volume, close_ms]


class MemoryHistoryStore:
    def __init__(self, initial: Sequence[HourlyBar] = ()) -> None:
        self.bars: dict[tuple[str, datetime], HourlyBar] = {
            (bar.asset, bar.hour_start): bar for bar in initial
        }

    def latest_hour(self, asset: str) -> datetime | None:
        hours = [bar.hour_start for (name, _), bar in self.bars.items() if name == asset]
        return max(hours) if hours else None

    def insert_bars(self, bars: Sequence[HourlyBar]) -> int:
        added = 0
        for bar in bars:
            key = (bar.asset, bar.hour_start)
            if key not in self.bars:
                self.bars[key] = bar
                added += 1
        return added


class ScriptedKlineSource:
    def __init__(self, pages: Sequence[list[object]]) -> None:
        self._pages = list(pages)
        self.calls: list[tuple[str, int, int]] = []

    def fetch(self, symbol: str, start_milliseconds: int, limit: int) -> list[object]:
        self.calls.append((symbol, start_milliseconds, limit))
        return self._pages.pop(0) if self._pages else []


def test_validate_asset_and_binance_symbol():
    assert validate_asset(" btc ") == "BTC"
    assert binance_symbol("eth") == "ETHUSDT"
    for invalid in ["", "   ", "BTC-USD", "A" * 21, "USDT", "usdc", "DAI", "FDUSD"]:
        with pytest.raises(HistoryError):
            validate_asset(invalid)


def test_parse_klines_validates_shape_order_hour_boundary_ohlc_and_unfinished_candle():
    base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    rows = [
        make_raw_kline(base, "100", "110", "90", "105", "0"),
        make_raw_kline(base + HOUR, "105", "108", "101", "102", "4.5"),
        make_raw_kline(base + 2 * HOUR, "102", "104", "100", "103", "2.0"),
    ]
    bars = parse_klines("BTC", rows, now=base + 2 * HOUR)
    assert len(bars) == 2
    assert bars[0].hour_start == base
    assert bars[0].volume == Decimal("0")
    assert bars[1].hour_start == base + HOUR
    assert bars[1].close == Decimal("102")

    with pytest.raises(HistoryError, match="shape"):
        parse_klines("BTC", [[0, "1", "1", "1", "1", "1"]], now=base + 5 * HOUR)

    with pytest.raises(HistoryError, match="hour boundary"):
        parse_klines(
            "BTC",
            [[int(base.timestamp() * 1000) + 60_000, "1", "1", "1", "1", "1", 1]],
            now=base + 5 * HOUR,
        )

    with pytest.raises(HistoryError, match="hour boundary"):
        parse_klines(
            "BTC",
            [[True, "1", "1", "1", "1", "1", 1]],
            now=base + 5 * HOUR,
        )

    with pytest.raises(HistoryError, match="ascending"):
        parse_klines(
            "BTC",
            [make_raw_kline(base + HOUR), make_raw_kline(base + HOUR)],
            now=base + 5 * HOUR,
        )

    with pytest.raises(HistoryError, match="ascending"):
        parse_klines(
            "BTC",
            [make_raw_kline(base + HOUR), make_raw_kline(base)],
            now=base + 5 * HOUR,
        )

    for bad_ohlc in [
        ("0", "10", "0", "5", "1"),
        ("10", "12", "11", "11", "1"),
        ("10", "12", "8", "7", "1"),
        ("10", "9", "8", "8", "1"),
        ("10", "11", "8", "12", "1"),
        ("10", "12", "8", "11", "-1"),
        ("NaN", "12", "8", "11", "1"),
    ]:
        with pytest.raises(HistoryError):
            parse_klines(
                "BTC",
                [make_raw_kline(base, *bad_ohlc)],
                now=base + 5 * HOUR,
            )


def test_binance_kline_source_handles_params_retries_errors_and_size_cap():
    base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    sample = [make_raw_kline(base)]
    seen_urls: list[httpx.URL] = []
    responses = [
        httpx.Response(429, headers={"retry-after": "5"}),
        httpx.Response(418, headers={"retry-after": "not-a-number"}),
        httpx.Response(200, json=sample),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(request.url)
        return responses.pop(0)

    sleeps: list[float] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        source = BinanceKlineSource(client, base_url="https://mock.test", sleep=sleeps.append)
        rows = source.fetch("BTCUSDT", 3_600_000, 1000)

    assert rows == sample
    assert sleeps == [5.0, 60.0]
    assert seen_urls[0].params["symbol"] == "BTCUSDT"
    assert seen_urls[0].params["interval"] == "1h"
    assert seen_urls[0].params["startTime"] == "3600000"
    assert seen_urls[0].params["limit"] == "1000"

    def always_400(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"code": -1121, "msg": "Invalid symbol."})

    with httpx.Client(transport=httpx.MockTransport(always_400)) as client:
        source = BinanceKlineSource(client, base_url="https://mock.test", sleep=lambda _: None)
        with pytest.raises(HistoryError, match="no FAKEUSDT market"):
            source.fetch("FAKEUSDT", 0, 1000)

    def non_list(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    with httpx.Client(transport=httpx.MockTransport(non_list)) as client:
        source = BinanceKlineSource(client, base_url="https://mock.test", sleep=lambda _: None)
        with pytest.raises(HistoryError, match="unexpected shape"):
            source.fetch("BTCUSDT", 0, 1000)

    def oversized(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"[" + b" " * (MAX_RESPONSE_BYTES + 10) + b"]")

    with httpx.Client(transport=httpx.MockTransport(oversized)) as client:
        source = BinanceKlineSource(client, base_url="https://mock.test", sleep=lambda _: None)
        with pytest.raises(HistoryError, match="too large"):
            source.fetch("BTCUSDT", 0, 1000)


def test_backfill_asset_resumes_paginates_stops_short_unfinished_and_respects_max_pages():
    base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    existing = HourlyBar(
        "BTC", base, Decimal("100"), Decimal("101"), Decimal("99"), Decimal("100"), Decimal("1")
    )
    store = MemoryHistoryStore([existing])
    page_one = [make_raw_kline(base + (index + 1) * HOUR) for index in range(KLINE_LIMIT)]
    page_two = [
        make_raw_kline(base + (KLINE_LIMIT + 1) * HOUR),
        make_raw_kline(base + (KLINE_LIMIT + 2) * HOUR),
    ]
    source = ScriptedKlineSource([page_one, page_two])
    pauses: list[float] = []
    now = base + (KLINE_LIMIT + 5) * HOUR

    report = backfill_asset(
        "btc",
        source,
        store,
        now=lambda: now,
        pause=pauses.append,
    )

    assert report.asset == "BTC"
    assert report.inserted == KLINE_LIMIT + 2
    assert report.first_hour == base + HOUR
    assert report.last_hour == base + (KLINE_LIMIT + 2) * HOUR
    assert source.calls == [
        ("BTCUSDT", int((base + HOUR).timestamp() * 1000), KLINE_LIMIT),
        ("BTCUSDT", int((base + (KLINE_LIMIT + 1) * HOUR).timestamp() * 1000), KLINE_LIMIT),
    ]
    assert pauses == [PAGE_PAUSE_SECONDS]

    capped_store = MemoryHistoryStore()
    full_page_a = [make_raw_kline(base + index * HOUR) for index in range(KLINE_LIMIT)]
    full_page_b = [
        make_raw_kline(base + (KLINE_LIMIT + index) * HOUR) for index in range(KLINE_LIMIT)
    ]
    capped_source = ScriptedKlineSource([full_page_a, full_page_b])
    capped_report = backfill_asset(
        "ETH",
        capped_source,
        capped_store,
        now=lambda: base + (3 * KLINE_LIMIT) * HOUR,
        pause=lambda _: None,
        max_pages=1,
    )
    assert len(capped_source.calls) == 1
    assert capped_report.inserted == KLINE_LIMIT

    unfinished_store = MemoryHistoryStore()
    full_with_unfinished = [make_raw_kline(base + index * HOUR) for index in range(KLINE_LIMIT)]
    unfinished_source = ScriptedKlineSource([full_with_unfinished, [make_raw_kline(base)]])
    unfinished_report = backfill_asset(
        "SOL",
        unfinished_source,
        unfinished_store,
        now=lambda: base + (KLINE_LIMIT - 1) * HOUR,
        pause=lambda _: None,
    )
    assert len(unfinished_source.calls) == 1
    assert unfinished_report.inserted == KLINE_LIMIT - 1


def test_history_cli_exit_codes():
    assert history_cli.main(["--asset", "USDT"]) == history_cli.EXIT_ABORTED

    with patch.object(
        PostgresHistoryStore,
        "connect",
        side_effect=HistoryStoreError("connection refused"),
    ):
        assert history_cli.main(["--asset", "BTC"]) == history_cli.EXIT_ABORTED

    class DummyStore:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    dummy = DummyStore()
    seen: list[str] = []

    def fake_backfill(asset, _source, _store, _now):
        seen.append(asset)
        if asset == "BAD":
            raise HistoryError("no market")
        return BackfillReport(asset=asset, inserted=3, first_hour=None, last_hour=None)

    with (
        patch.object(PostgresHistoryStore, "connect", return_value=dummy),
        patch.object(history_cli, "backfill_asset", side_effect=fake_backfill),
    ):
        code = history_cli.main(["--asset", "eth", "--asset", "BAD", "--asset", "ETH"])
    assert code == history_cli.EXIT_ASSET_FAILED
    assert seen == ["BAD", "ETH"]
    assert dummy.closed is True

    ok_dummy = DummyStore()
    with (
        patch.object(PostgresHistoryStore, "connect", return_value=ok_dummy),
        patch.object(history_cli, "backfill_asset", side_effect=fake_backfill),
    ):
        code = history_cli.main(["--asset", "BTC"])
    assert code == history_cli.EXIT_OK
    assert ok_dummy.closed is True


def test_postgres_history_store_serializes_runs_and_rolls_back_on_error():
    class FakeCursor:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail
            self.rowcount = 0
            self.executed: list[tuple[str, object]] = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params):
            if self.fail:
                raise psycopg.OperationalError("boom")
            self.executed.append((query, params))

        def executemany(self, query, rows):
            if self.fail:
                raise psycopg.OperationalError("boom")
            self.executed.append((query, rows))
            self.rowcount = len(rows)

        def fetchone(self):
            return (datetime(2026, 6, 1, 0, 0, tzinfo=UTC),)

        def fetchall(self):
            return [(datetime(2026, 6, 1, 0, 0, tzinfo=UTC), 100.0, 105.0, 95.0)]

    class FakeConnection:
        def __init__(self, *, fail: bool = False) -> None:
            self.cursor_obj = FakeCursor(fail=fail)
            self.commits = 0
            self.rollbacks = 0

        def cursor(self):
            return self.cursor_obj

        def commit(self):
            self.commits += 1

        def rollback(self):
            self.rollbacks += 1

        def close(self):
            pass

    conn = FakeConnection()
    store = PostgresHistoryStore(conn)
    assert store.latest_hour("BTC") == datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    assert len(store.hourly_closes("BTC")) == 1
    bar = HourlyBar(
        "BTC",
        datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        Decimal("100"),
        Decimal("105"),
        Decimal("95"),
        Decimal("102"),
        Decimal("5"),
    )
    assert store.insert_bars([bar]) == 1

    valid_run = ModelRunRecord(
        task="vol",
        model="ewma",
        asset="BTC",
        horizon_days=1,
        params={"lambda": 0.94},
        data_snapshot=b"\x01" * 32,
        git_commit="abc1234",
        metrics={"qlike": 0.4},
        champion=True,
    )
    store.insert_model_runs([valid_run])
    _, inserted_rows = conn.cursor_obj.executed[-1]
    assert json.loads(inserted_rows[0][8]) == {"qlike": 0.4}

    nan_run = ModelRunRecord(
        task="vol",
        model="ewma",
        asset="BTC",
        horizon_days=1,
        params={},
        data_snapshot=b"\x01" * 32,
        git_commit="abc1234",
        metrics={"qlike": float("nan")},
        champion=False,
    )
    with pytest.raises(HistoryStoreError):
        store.insert_model_runs([nan_run])

    failing_conn = FakeConnection(fail=True)
    failing_store = PostgresHistoryStore(failing_conn)
    with pytest.raises(HistoryStoreError):
        failing_store.insert_bars([bar])
    assert failing_conn.rollbacks == 1
