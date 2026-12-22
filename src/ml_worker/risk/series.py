import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import numpy as np

HOURS_PER_DAY = 24
MIN_HISTORY_DAYS = 730
VARIANCE_FLOOR = 1e-12


@dataclass(frozen=True)
class HourlyClose:
    hour_start: datetime
    close: float
    high: float
    low: float


@dataclass(frozen=True)
class DailySeries:
    asset: str
    days: tuple[date, ...]
    returns: np.ndarray
    realized_variance: np.ndarray
    range_variance: np.ndarray

    def __len__(self) -> int:
        return len(self.days)

    def head(self, length: int) -> "DailySeries":
        return DailySeries(
            self.asset,
            self.days[:length],
            self.returns[:length],
            self.realized_variance[:length],
            self.range_variance[:length],
        )

    def snapshot_hash(self) -> bytes:
        digest = hashlib.sha256()
        digest.update(self.asset.encode("ascii"))
        digest.update(np.ascontiguousarray(self.returns, dtype="<f8").tobytes())
        digest.update(np.ascontiguousarray(self.realized_variance, dtype="<f8").tobytes())
        digest.update(np.ascontiguousarray(self.range_variance, dtype="<f8").tobytes())
        digest.update(len(self.days).to_bytes(8, "big"))
        for day in self.days:
            digest.update(day.toordinal().to_bytes(4, "big"))
        return digest.digest()


def _valid_bar(bar: HourlyClose) -> bool:
    prices = (bar.close, bar.high, bar.low)
    return (
        all(np.isfinite(price) and price > 0 for price in prices)
        and bar.low <= bar.close <= bar.high
    )


def _complete_day(hours: Sequence[HourlyClose]) -> bool:
    stamps = [bar.hour_start.astimezone(UTC) for bar in hours]
    return (
        [stamp.hour for stamp in stamps] == list(range(HOURS_PER_DAY))
        and all(
            stamp.minute == 0 and stamp.second == 0 and stamp.microsecond == 0
            for stamp in stamps
        )
        and all(_valid_bar(bar) for bar in hours)
    )


def daily_series(asset: str, bars: Sequence[HourlyClose]) -> DailySeries:
    by_day: dict[date, list[HourlyClose]] = {}
    for bar in bars:
        hour = bar.hour_start.astimezone(UTC)
        by_day.setdefault(hour.date(), []).append(bar)
    days: list[date] = []
    returns: list[float] = []
    realized: list[float] = []
    ranges: list[float] = []
    previous_close: float | None = None
    previous_day: date | None = None
    for day in sorted(by_day):
        hours = sorted(by_day[day], key=lambda bar: bar.hour_start)
        complete = _complete_day(hours)
        contiguous = previous_day is not None and day - previous_day == timedelta(days=1)
        if complete and contiguous and previous_close is not None:
            values = _day_values(previous_close, hours)
            if values is None:
                previous_close = None
                previous_day = None
                continue
            days.append(day)
            returns.append(values[0])
            realized.append(values[1])
            ranges.append(values[2])
        previous_close = hours[-1].close if complete else None
        previous_day = day if complete else None
    return DailySeries(
        asset,
        tuple(days),
        np.array(returns, dtype=float),
        np.array(realized, dtype=float),
        np.array(ranges, dtype=float),
    )


def _day_values(
    previous_close: float, hours: Sequence[HourlyClose]
) -> tuple[float, float, float] | None:
    closes = np.array([previous_close] + [bar.close for bar in hours], dtype=float)
    hourly_returns = np.diff(np.log(closes))
    log_ranges = np.log(
        np.array([bar.high for bar in hours]) / np.array([bar.low for bar in hours])
    )
    day_return = float(np.log(closes[-1] / closes[0]))
    realized = float(np.sum(hourly_returns**2))
    range_variance = float(np.sum(log_ranges**2) / (4.0 * np.log(2.0)))
    if not all(np.isfinite(value) for value in (day_return, realized, range_variance)):
        return None
    return day_return, max(realized, VARIANCE_FLOOR), max(range_variance, VARIANCE_FLOOR)


def future_sum(values: np.ndarray, start: int, horizon: int) -> float:
    return float(np.sum(values[start : start + horizon]))


def hourly_log_returns(bars: Sequence[HourlyClose]) -> dict[date, np.ndarray]:
    by_day: dict[date, list[HourlyClose]] = {}
    for bar in bars:
        by_day.setdefault(bar.hour_start.astimezone(UTC).date(), []).append(bar)
    result: dict[date, np.ndarray] = {}
    previous_close: float | None = None
    previous_day: date | None = None
    for day in sorted(by_day):
        hours = sorted(by_day[day], key=lambda bar: bar.hour_start)
        complete = _complete_day(hours)
        contiguous = previous_day is not None and day - previous_day == timedelta(days=1)
        if complete and contiguous and previous_close is not None:
            closes = np.array([previous_close] + [bar.close for bar in hours], dtype=float)
            returns = np.diff(np.log(closes))
            if np.isfinite(returns).all():
                result[day] = returns
        previous_close = hours[-1].close if complete else None
        previous_day = day if complete else None
    return result
