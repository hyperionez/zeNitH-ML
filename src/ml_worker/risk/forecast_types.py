import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Protocol
from uuid import UUID

from ml_worker.risk.anomaly import MarketAnomalyDraft
from ml_worker.risk.covariance import CorrelationSnapshotDraft
from ml_worker.risk.regime import RegimeSnapshotDraft
from ml_worker.risk.series import HourlyClose
from ml_worker.risk.store import ChampionRun, ForecastDraft, ModelRunRecord

DAY = timedelta(days=1)
RUN_AFTER_MIDNIGHT = timedelta(minutes=10)
MAX_SLEEP_SECONDS = 300.0
FAILURE_RETRY_SECONDS = 1800.0
EXIT_OK = 0
EXIT_ASSET_FAILED = 1
EXIT_ABORTED = 2


class ForecastError(RuntimeError):
    pass


class ForecastStore(Protocol):
    def latest_hour(self, asset: str) -> datetime | None: ...

    def insert_bars(self, bars: Sequence[object]) -> int: ...

    def hourly_closes(self, asset: str) -> list[HourlyClose]: ...

    def insert_model_runs(self, runs: Sequence[ModelRunRecord]) -> list[UUID]: ...

    def forecast_assets(self) -> list[str]: ...

    def has_forecast(self, asset: str, valid_from: datetime) -> bool: ...

    def append_forecasts(
        self, drafts: Sequence[ForecastDraft], now: Callable[[], datetime]
    ) -> list[object]: ...

    def has_correlation_snapshot(self, as_of_date: date) -> bool: ...

    def latest_covariance_champion(self) -> ChampionRun | None: ...

    def insert_correlation_snapshot(self, draft: CorrelationSnapshotDraft) -> bool: ...

    def has_regime_snapshot(self, asset: str, as_of_date: date) -> bool: ...

    def latest_regime_champion(self, asset: str) -> ChampionRun | None: ...

    def insert_regime_snapshot(self, draft: RegimeSnapshotDraft) -> bool: ...

    def latest_anomaly_run(self, asset: str) -> ChampionRun | None: ...

    def insert_market_anomalies(self, drafts: Sequence[MarketAnomalyDraft]) -> int: ...


@dataclass(frozen=True)
class DailyReport:
    day: datetime
    written: tuple[str, ...]
    skipped: tuple[str, ...]
    failed: tuple[str, ...]


def forecast_day(now: datetime) -> datetime:
    if now.tzinfo is None:
        raise ForecastError("clock must be timezone aware")
    moment = now.astimezone(UTC)
    return datetime(moment.year, moment.month, moment.day, tzinfo=UTC)


def next_run_at(now: datetime) -> datetime:
    scheduled = forecast_day(now) + RUN_AFTER_MIDNIGHT
    return scheduled if now.astimezone(UTC) < scheduled else scheduled + DAY


def run_forever(
    now: Callable[[], datetime],
    run: Callable[[], int],
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    while True:
        status = run()
        target = next_run_at(now())
        if status != EXIT_OK:
            target = min(target, now() + timedelta(seconds=FAILURE_RETRY_SECONDS))
        while (remaining := (target - now()).total_seconds()) > 0:
            sleep(min(remaining, MAX_SLEEP_SECONDS))
