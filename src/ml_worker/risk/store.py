import json
import os
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

import psycopg

from ml_worker.risk.forecast_hash import (
    FORECAST_HASH_VERSION_V1,
    GENESIS,
    ForecastHashError,
    ForecastRecord,
    canonical_forecast_payload,
    chain_hash,
    leaf_hash,
)
from ml_worker.risk.history import SOURCE, HourlyBar
from ml_worker.risk.series import HourlyClose

CONNECT_TIMEOUT_SECONDS = 10
MAX_PARAMS_BYTES = 16_384
MAX_METRICS_BYTES = 65_536
SNAPSHOT_BYTES = 32
APPLICATION_NAME = "zenith-ml-history"

SELECT_LATEST_HOUR = "SELECT max(hour_start) FROM price_history_1h WHERE asset = %s"
INSERT_BAR = """
INSERT INTO price_history_1h (asset, hour_start, open, high, low, close, volume, source)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (asset, hour_start) DO NOTHING
"""

SELECT_HOURLY_CLOSES = """
SELECT hour_start, close::float8, high::float8, low::float8
FROM price_history_1h
WHERE asset = %s
ORDER BY hour_start
"""
INSERT_MODEL_RUN = """
INSERT INTO model_runs (
  run_id, task, model, asset, horizon_days, params, data_snapshot, git_commit, metrics, champion
)
VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s)
"""
SELECT_FORECAST_ASSETS = "SELECT asset FROM forecast_assets ORDER BY asset"
SELECT_FORECAST_EXISTS = "SELECT 1 FROM forecasts WHERE asset = %s AND valid_from = %s LIMIT 1"
FORECAST_LOCK_KEY = 7_301_001
LOCK_FORECASTS = "SELECT pg_advisory_xact_lock(%s)"
SELECT_FORECAST_HEAD = "SELECT seq, chain_hash FROM forecasts ORDER BY seq DESC LIMIT 1"
INSERT_FORECAST = """
INSERT INTO forecasts (
  seq, forecast_id, created_at, model_run_id, asset, target, value,
  valid_from, valid_to, hash_version, salt, leaf_hash, chain_hash
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""
SALT_BYTES = 32


@dataclass(frozen=True)
class ForecastDraft:
    asset: str
    target: str
    value: Decimal
    model_run_id: uuid.UUID
    valid_from: datetime
    valid_to: datetime


def _random_salt() -> bytes:
    return os.urandom(SALT_BYTES)


def _forecast_rows(
    drafts: Sequence[ForecastDraft],
    head: tuple[int, bytes] | None,
    created_at: datetime,
    salt: Callable[[], bytes],
) -> tuple[list[tuple[object, ...]], list[ForecastRecord]]:
    previous_seq, previous_hash = (0, GENESIS) if head is None else (head[0], bytes(head[1]))
    rows: list[tuple[object, ...]] = []
    records: list[ForecastRecord] = []
    for offset, draft in enumerate(drafts, start=1):
        record = ForecastRecord(
            seq=previous_seq + offset,
            forecast_id=uuid.uuid4(),
            created_at=created_at,
            model_run_id=draft.model_run_id,
            asset=draft.asset,
            target=draft.target,
            value=draft.value,
            valid_from=draft.valid_from,
            valid_to=draft.valid_to,
        )
        payload = canonical_forecast_payload(record)
        record_salt = salt()
        leaf = leaf_hash(record_salt, payload)
        previous_hash = chain_hash(previous_hash, leaf)
        value_text = json.loads(payload)["value"]
        rows.append(
            (
                record.seq,
                record.forecast_id,
                record.created_at,
                record.model_run_id,
                record.asset,
                record.target,
                value_text,
                record.valid_from,
                record.valid_to,
                FORECAST_HASH_VERSION_V1,
                record_salt,
                leaf,
                previous_hash,
            )
        )
        records.append(record)
    return rows, records


@dataclass(frozen=True)
class ModelRunRecord:
    task: str
    model: str
    asset: str
    horizon_days: int
    params: dict[str, object]
    data_snapshot: bytes
    git_commit: str
    metrics: dict[str, object]
    champion: bool


class HistoryStoreError(RuntimeError):
    pass


def _bounded_json(value: object, limit: int, field: str) -> str:
    if not isinstance(value, dict):
        raise HistoryStoreError(f"model run {field} must be an object")
    try:
        text = json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise HistoryStoreError(f"model run {field} is not valid JSON") from error
    if len(text.encode("utf-8")) >= limit:
        raise HistoryStoreError(f"model run {field} is too large")
    return text


def _model_run_row(run: ModelRunRecord, run_id: uuid.UUID) -> tuple[object, ...]:
    if not isinstance(run.data_snapshot, bytes) or len(run.data_snapshot) != SNAPSHOT_BYTES:
        raise HistoryStoreError("model run data snapshot must be 32 bytes")
    return (
        run_id,
        run.task,
        run.model,
        run.asset,
        run.horizon_days,
        _bounded_json(run.params, MAX_PARAMS_BYTES, "params"),
        run.data_snapshot,
        run.git_commit,
        _bounded_json(run.metrics, MAX_METRICS_BYTES, "metrics"),
        run.champion,
    )


class PostgresHistoryStore:
    def __init__(self, connection: psycopg.Connection) -> None:
        self._connection = connection

    @classmethod
    def connect(cls, conninfo: str) -> "PostgresHistoryStore":
        try:
            connection = psycopg.connect(
                conninfo,
                autocommit=False,
                connect_timeout=CONNECT_TIMEOUT_SECONDS,
                application_name=APPLICATION_NAME,
            )
        except psycopg.Error as error:
            raise HistoryStoreError(
                f"database connection failed: {type(error).__name__}"
            ) from error
        return cls(connection)

    def close(self) -> None:
        self._connection.close()

    def latest_hour(self, asset: str) -> datetime | None:
        try:
            with self._connection.cursor() as cursor:
                cursor.execute(SELECT_LATEST_HOUR, (asset,))
                row = cursor.fetchone()
            self._connection.commit()
        except psycopg.Error as error:
            self._connection.rollback()
            raise HistoryStoreError(
                f"reading price history failed: {type(error).__name__}"
            ) from error
        return None if row is None else row[0]

    def insert_bars(self, bars: Sequence[HourlyBar]) -> int:
        rows = [
            (
                bar.asset,
                bar.hour_start,
                bar.open,
                bar.high,
                bar.low,
                bar.close,
                bar.volume,
                SOURCE,
            )
            for bar in bars
        ]
        try:
            with self._connection.cursor() as cursor:
                cursor.executemany(INSERT_BAR, rows)
                inserted = cursor.rowcount
            self._connection.commit()
        except psycopg.Error as error:
            self._connection.rollback()
            raise HistoryStoreError(
                f"writing price history failed: {type(error).__name__}"
            ) from error
        return max(inserted, 0)

    def hourly_closes(self, asset: str) -> list[HourlyClose]:
        try:
            with self._connection.cursor() as cursor:
                cursor.execute(SELECT_HOURLY_CLOSES, (asset,))
                rows = cursor.fetchall()
            self._connection.commit()
        except psycopg.Error as error:
            self._connection.rollback()
            raise HistoryStoreError(
                f"reading price history failed: {type(error).__name__}"
            ) from error
        return [HourlyClose(row[0], row[1], row[2], row[3]) for row in rows]

    def insert_model_runs(self, runs: Sequence[ModelRunRecord]) -> list[uuid.UUID]:
        run_ids = [uuid.uuid4() for _ in runs]
        rows = [_model_run_row(run, run_id) for run, run_id in zip(runs, run_ids, strict=True)]
        try:
            with self._connection.cursor() as cursor:
                cursor.executemany(INSERT_MODEL_RUN, rows)
            self._connection.commit()
        except psycopg.Error as error:
            self._connection.rollback()
            raise HistoryStoreError(
                f"writing model runs failed: {type(error).__name__}"
            ) from error
        return run_ids

    def forecast_assets(self) -> list[str]:
        try:
            with self._connection.cursor() as cursor:
                cursor.execute(SELECT_FORECAST_ASSETS)
                rows = cursor.fetchall()
            self._connection.commit()
        except psycopg.Error as error:
            self._connection.rollback()
            raise HistoryStoreError(
                f"reading forecast assets failed: {type(error).__name__}"
            ) from error
        return [row[0] for row in rows]

    def has_forecast(self, asset: str, valid_from: datetime) -> bool:
        try:
            with self._connection.cursor() as cursor:
                cursor.execute(SELECT_FORECAST_EXISTS, (asset, valid_from))
                row = cursor.fetchone()
            self._connection.commit()
        except psycopg.Error as error:
            self._connection.rollback()
            raise HistoryStoreError(
                f"reading forecasts failed: {type(error).__name__}"
            ) from error
        return row is not None

    def append_forecasts(
        self,
        drafts: Sequence[ForecastDraft],
        now: Callable[[], datetime],
        salt: Callable[[], bytes] = _random_salt,
    ) -> list[ForecastRecord]:
        if not drafts:
            return []
        try:
            with self._connection.cursor() as cursor:
                cursor.execute(LOCK_FORECASTS, (FORECAST_LOCK_KEY,))
                cursor.execute(SELECT_FORECAST_HEAD)
                head = cursor.fetchone()
                rows, records = _forecast_rows(drafts, head, now(), salt)
                cursor.executemany(INSERT_FORECAST, rows)
            self._connection.commit()
        except psycopg.Error as error:
            self._connection.rollback()
            raise HistoryStoreError(
                f"writing forecasts failed: {type(error).__name__}"
            ) from error
        except ForecastHashError as error:
            self._connection.rollback()
            raise HistoryStoreError(f"forecast is not hashable: {error}") from error
        return records
