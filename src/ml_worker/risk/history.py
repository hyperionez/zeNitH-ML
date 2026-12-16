import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation
from typing import Protocol

import httpx

BINANCE_BASE_URL = "https://data-api.binance.vision"
KLINES_PATH = "/api/v3/klines"
SOURCE = "binance"
QUOTE_ASSET = "USDT"
INTERVAL = "1h"
KLINE_LIMIT = 1000
HOUR = timedelta(hours=1)
HOUR_MILLISECONDS = 3_600_000
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
REQUEST_TIMEOUT_SECONDS = 30.0
CONNECT_TIMEOUT_SECONDS = 10.0
PAGE_PAUSE_SECONDS = 0.25
MAX_RATE_LIMIT_RETRIES = 3
MAX_RETRY_AFTER_SECONDS = 120
DEFAULT_MAX_PAGES = 200
USER_AGENT = "zenith-ml-history"
MAX_DECIMAL_CHARACTERS = 64
STORED_SCALE = Decimal("1e-18")
STORED_CONTEXT = Context(prec=40)
MAX_PRICE = Decimal("1e10")
MAX_VOLUME = Decimal("1e20")
ASSET_PATTERN = re.compile(r"[A-Z0-9]{1,20}")
RATE_LIMIT_STATUSES = frozenset({418, 429})
STABLE_ASSETS = frozenset({"USDT", "USDC", "FDUSD", "DAI", "TUSD", "BUSD"})


class HistoryError(RuntimeError):
    pass


class UnlistedMarketError(HistoryError):
    pass


@dataclass(frozen=True)
class HourlyBar:
    asset: str
    hour_start: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal


class KlineSource(Protocol):
    def fetch(self, symbol: str, start_milliseconds: int, limit: int) -> list[object]: ...


class HistoryStore(Protocol):
    def latest_hour(self, asset: str) -> datetime | None: ...

    def insert_bars(self, bars: Sequence[HourlyBar]) -> int: ...


def validate_asset(asset: str) -> str:
    normalized = asset.strip().upper()
    if not ASSET_PATTERN.fullmatch(normalized):
        raise HistoryError(f"asset symbol is not valid: {asset!r}")
    if normalized in STABLE_ASSETS:
        raise HistoryError(f"stablecoin {normalized} has no volatility history")
    return normalized


def binance_symbol(asset: str) -> str:
    return f"{validate_asset(asset)}{QUOTE_ASSET}"


def create_http_client() -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS),
        follow_redirects=False,
        trust_env=False,
        headers={"user-agent": USER_AGENT},
    )


class BinanceKlineSource:
    def __init__(
        self,
        client: httpx.Client,
        base_url: str = BINANCE_BASE_URL,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._url = base_url.rstrip("/") + KLINES_PATH
        self._sleep = sleep

    def fetch(self, symbol: str, start_milliseconds: int, limit: int) -> list[object]:
        params = {
            "symbol": symbol,
            "interval": INTERVAL,
            "startTime": str(start_milliseconds),
            "limit": str(limit),
        }
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            try:
                with self._client.stream("GET", self._url, params=params) as response:
                    if response.status_code in RATE_LIMIT_STATUSES:
                        if attempt == MAX_RATE_LIMIT_RETRIES:
                            raise HistoryError("Binance is rate limiting requests")
                        self._sleep(_retry_after(response))
                        continue
                    if response.status_code == 400:
                        raise UnlistedMarketError(f"Binance has no {symbol} market")
                    if response.status_code != 200:
                        raise HistoryError(
                            f"Binance answered HTTP {response.status_code}"
                        )
                    body = _read_capped(response)
            except httpx.HTTPError as error:
                raise HistoryError(
                    f"Binance request failed: {type(error).__name__}"
                ) from error
            try:
                rows = json.loads(body)
            except ValueError as error:
                raise HistoryError("Binance answered malformed JSON") from error
            if not isinstance(rows, list):
                raise HistoryError("Binance answered an unexpected shape")
            return rows
        raise HistoryError("Binance is rate limiting requests")


def _ascii_integer(raw: str | None) -> int | None:
    if raw is None or not raw.isascii() or not raw.isdigit() or len(raw) > 18:
        return None
    return int(raw)


def _retry_after(response: httpx.Response) -> float:
    parsed = _ascii_integer(response.headers.get("retry-after"))
    seconds = 60 if parsed is None else parsed
    return float(min(max(seconds, 1), MAX_RETRY_AFTER_SECONDS))


def _read_capped(response: httpx.Response) -> bytes:
    declared = _ascii_integer(response.headers.get("content-length"))
    if declared is not None and declared > MAX_RESPONSE_BYTES:
        raise HistoryError("Binance response is too large")
    collected = bytearray()
    for chunk in response.iter_bytes():
        collected.extend(chunk)
        if len(collected) > MAX_RESPONSE_BYTES:
            raise HistoryError("Binance response is too large")
    return bytes(collected)


def _bounded_decimal(value: object, maximum: Decimal, positive: bool) -> Decimal:
    if not isinstance(value, str) or len(value) > MAX_DECIMAL_CHARACTERS:
        raise HistoryError("kline value is not a short decimal string")
    try:
        number = Decimal(value)
    except InvalidOperation as error:
        raise HistoryError("kline value is not a decimal") from error
    if not number.is_finite() or number < 0 or number >= maximum:
        raise HistoryError("kline value is negative, not finite or too large")
    stored = number.quantize(STORED_SCALE, rounding=ROUND_HALF_EVEN, context=STORED_CONTEXT)
    if stored >= maximum:
        raise HistoryError("kline value is too large")
    if positive and stored <= 0:
        raise HistoryError("kline price must be positive at 18 decimals")
    return stored


def _hour_from_milliseconds(milliseconds: int) -> datetime:
    try:
        return datetime.fromtimestamp(milliseconds / 1000, tz=UTC)
    except (OverflowError, OSError, ValueError) as error:
        raise HistoryError("kline time is out of range") from error


def parse_klines(asset: str, rows: Sequence[object], now: datetime) -> list[HourlyBar]:
    bars: list[HourlyBar] = []
    previous: datetime | None = None
    for row in rows:
        if not isinstance(row, list) or len(row) < 7:
            raise HistoryError("kline row has an unexpected shape")
        open_time, close_time = row[0], row[6]
        if (
            not isinstance(open_time, int)
            or isinstance(open_time, bool)
            or not isinstance(close_time, int)
            or isinstance(close_time, bool)
            or open_time % HOUR_MILLISECONDS != 0
            or open_time < 0
        ):
            raise HistoryError("kline time is not an hour boundary")
        if close_time < open_time:
            raise HistoryError("kline close time precedes its open time")
        hour_start = _hour_from_milliseconds(open_time)
        if previous is not None and hour_start <= previous:
            raise HistoryError("klines are not in ascending order")
        previous = hour_start
        if hour_start + HOUR > now:
            break
        open_price, high, low, close = (
            _bounded_decimal(value, MAX_PRICE, positive=True) for value in row[1:5]
        )
        volume = _bounded_decimal(row[5], MAX_VOLUME, positive=False)
        if not (low <= min(open_price, close) and high >= max(open_price, close)):
            raise HistoryError("kline high/low do not bound open/close")
        bars.append(
            HourlyBar(asset, hour_start, open_price, high, low, close, volume)
        )
    return bars


@dataclass(frozen=True)
class BackfillReport:
    asset: str
    inserted: int
    first_hour: datetime | None
    last_hour: datetime | None


def backfill_asset(
    asset: str,
    source: KlineSource,
    store: HistoryStore,
    now: Callable[[], datetime],
    pause: Callable[[float], None] = time.sleep,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> BackfillReport:
    symbol = binance_symbol(asset)
    normalized = validate_asset(asset)
    latest = store.latest_hour(normalized)
    start = 0 if latest is None else int((latest + HOUR).timestamp() * 1000)
    inserted = 0
    first_hour: datetime | None = None
    last_hour: datetime | None = None
    for page in range(max_pages):
        if page > 0:
            pause(PAGE_PAUSE_SECONDS)
        rows = source.fetch(symbol, start, KLINE_LIMIT)
        bars = parse_klines(normalized, rows, now())
        if bars:
            next_start = int((bars[-1].hour_start + HOUR).timestamp() * 1000)
            if bars[0].hour_start.timestamp() * 1000 < start or next_start <= start:
                raise HistoryError("Binance returned hours before the requested start")
            inserted += store.insert_bars(bars)
            first_hour = first_hour or bars[0].hour_start
            last_hour = bars[-1].hour_start
            start = next_start
        if len(rows) < KLINE_LIMIT or len(bars) < len(rows):
            break
    return BackfillReport(normalized, inserted, first_hour, last_hour)
