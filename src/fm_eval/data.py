import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from fm_eval import FmEvalError
from ml_worker.risk.evaluation import HORIZONS, required_days
from ml_worker.risk.history import HistoryError, validate_asset
from ml_worker.risk.series import DailySeries, HourlyClose, daily_series

SNAPSHOT_VERSION = 1
META_FILE = "meta.json"
CONNECT_TIMEOUT_SECONDS = 10
APPLICATION_NAME = "zenith-fm-eval"
READ_ONLY_OPTIONS = "-c default_transaction_read_only=on"
WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{number}" for number in range(1, 10)}
    | {f"LPT{number}" for number in range(1, 10)}
)
OHLCVA_COLUMNS = ("open", "high", "low", "close", "volume", "amount")
CORE_MIN_DAYS = required_days(HORIZONS)

SELECT_FORECAST_ASSETS = "SELECT asset FROM forecast_assets ORDER BY asset"
SELECT_HOURLY_OHLCV = """
SELECT hour_start, open::float8, high::float8, low::float8, close::float8, volume::float8
FROM price_history_1h
WHERE asset = %s
ORDER BY hour_start
"""
SELECT_ACTIVE_CHAMPIONS = """
SELECT DISTINCT ON (asset, horizon_days)
  asset, horizon_days, model, run_id, data_snapshot, created_at
FROM model_runs
WHERE task = 'vol' AND champion = true AND horizon_days IN (1, 7)
ORDER BY asset, horizon_days, created_at DESC
"""
ALLOWED_QUERIES = (SELECT_FORECAST_ASSETS, SELECT_HOURLY_OHLCV, SELECT_ACTIVE_CHAMPIONS)


@dataclass(frozen=True)
class HourlyOhlcvBar:
    hour_start: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class DailyOhlcv:
    days: tuple[date, ...]
    values: np.ndarray


@dataclass(frozen=True)
class AssetDataset:
    asset: str
    series: DailySeries
    ohlcva: DailyOhlcv
    data_snapshot: str


@dataclass(frozen=True)
class ChampionRecord:
    asset: str
    horizon_days: int
    model: str
    created_at: str


def safe_asset(asset: str) -> str:
    if not isinstance(asset, str):
        raise FmEvalError("asset symbol must be text")
    device_name = asset.strip().split(".", 1)[0].upper()
    if device_name in WINDOWS_RESERVED_NAMES:
        raise FmEvalError(f"asset symbol is a reserved device name: {asset!r}")
    try:
        normalized = validate_asset(asset)
    except HistoryError as error:
        raise FmEvalError(str(error)) from error
    if normalized != asset:
        raise FmEvalError(f"asset symbol must be canonical: {asset!r}")
    return normalized


def asset_file(directory: Path, asset: str) -> Path:
    return directory / f"{safe_asset(asset)}.npz"


class ReadOnlyMarketStore:
    def __init__(self, connection: object) -> None:
        self._connection = connection

    @classmethod
    def connect(cls, conninfo: str) -> "ReadOnlyMarketStore":
        import psycopg

        try:
            connection = psycopg.connect(
                conninfo,
                autocommit=False,
                connect_timeout=CONNECT_TIMEOUT_SECONDS,
                application_name=APPLICATION_NAME,
                options=READ_ONLY_OPTIONS,
            )
            connection.read_only = True
        except psycopg.Error as error:
            raise FmEvalError(
                f"database connection failed: {type(error).__name__}"
            ) from error
        return cls(connection)

    def close(self) -> None:
        self._connection.close()

    def _fetch(
        self, query: str, parameters: tuple[object, ...] = ()
    ) -> list[tuple[object, ...]]:
        import psycopg

        if query not in ALLOWED_QUERIES:
            raise FmEvalError("query is not allowed in the read-only market store")
        try:
            with self._connection.cursor() as cursor:
                cursor.execute(query, parameters)
                rows = cursor.fetchall()
            self._connection.rollback()
        except psycopg.Error as error:
            self._connection.rollback()
            raise FmEvalError(
                f"reading market data failed: {type(error).__name__}"
            ) from error
        return rows

    def forecast_assets(self) -> list[str]:
        return [str(row[0]) for row in self._fetch(SELECT_FORECAST_ASSETS)]

    def hourly_bars(self, asset: str) -> list[HourlyOhlcvBar]:
        rows = self._fetch(SELECT_HOURLY_OHLCV, (safe_asset(asset),))
        return [
            HourlyOhlcvBar(
                row[0],
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
            )
            for row in rows
        ]

    def active_champions(self) -> list[ChampionRecord]:
        records = []
        for row in self._fetch(SELECT_ACTIVE_CHAMPIONS):
            created = row[5]
            records.append(
                ChampionRecord(
                    asset=str(row[0]),
                    horizon_days=int(row[1]),
                    model=str(row[2]),
                    created_at=created.isoformat()
                    if isinstance(created, datetime)
                    else str(created),
                )
            )
        return records


def _hour_day(bar: HourlyOhlcvBar) -> date:
    return bar.hour_start.astimezone(UTC).date()


def daily_ohlcva(series: DailySeries, bars: Sequence[HourlyOhlcvBar]) -> DailyOhlcv:
    by_day: dict[date, list[HourlyOhlcvBar]] = {}
    wanted = set(series.days)
    for bar in bars:
        day = _hour_day(bar)
        if day in wanted:
            by_day.setdefault(day, []).append(bar)
    rows = []
    for day in series.days:
        hours = sorted(by_day.get(day, []), key=lambda bar: bar.hour_start)
        if len(hours) != 24:
            raise FmEvalError(f"{series.asset} {day}: expected 24 hourly bars")
        open_price = hours[0].open
        high = max(bar.high for bar in hours)
        low = min(bar.low for bar in hours)
        close = hours[-1].close
        volume = sum(bar.volume for bar in hours)
        amount = volume * ((open_price + high + low + close) / 4.0)
        values = (open_price, high, low, close, volume, amount)
        if not (
            all(np.isfinite(value) for value in values)
            and open_price > 0
            and low > 0
            and high >= max(open_price, close)
            and low <= min(open_price, close)
            and volume >= 0
        ):
            raise FmEvalError(
                f"{series.asset} {day}: daily bar violates OHLCV invariants"
            )
        rows.append(values)
    return DailyOhlcv(series.days, np.array(rows, dtype=float).reshape(len(rows), 6))


def build_dataset(
    asset: str, bars: Sequence[HourlyOhlcvBar], end_day: date | None = None
) -> AssetDataset:
    asset = safe_asset(asset)
    kept = [bar for bar in bars if end_day is None or _hour_day(bar) <= end_day]
    closes = [HourlyClose(bar.hour_start, bar.close, bar.high, bar.low) for bar in kept]
    series = daily_series(asset, closes)
    ohlcva = daily_ohlcva(series, kept)
    return AssetDataset(asset, series, ohlcva, series.snapshot_hash().hex())


def is_core(dataset: AssetDataset) -> bool:
    return len(dataset.series) >= CORE_MIN_DAYS


def _atomic_write_bytes(path: Path, writer: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            writer(stream)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def save_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    _atomic_write_bytes(path, lambda stream: np.savez(stream, **arrays))


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def write_json(path: Path, payload: object) -> None:
    text = json.dumps(
        payload, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False
    )
    _atomic_write_bytes(
        path, lambda stream: stream.write((text + "\n").encode("utf-8"))
    )


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def ohlcva_digest(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return hashlib.sha256(array.tobytes()).hexdigest()


def valid_ohlcva(values: np.ndarray) -> bool:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != 6 or not np.isfinite(array).all():
        return False
    opens, highs, lows, closes, volumes, amounts = array.T
    return bool(
        np.all(opens > 0)
        and np.all(lows > 0)
        and np.all(highs >= np.maximum(opens, closes))
        and np.all(lows <= np.minimum(opens, closes))
        and np.all(volumes >= 0)
        and np.all(amounts >= 0)
    )


def save_snapshot(
    directory: Path,
    datasets: Sequence[AssetDataset],
    end_day: date | None,
    champions: Sequence[ChampionRecord],
    excluded: dict[str, str],
) -> dict[str, object]:
    directory.mkdir(parents=True, exist_ok=True)
    assets = []
    for dataset in datasets:
        series = dataset.series
        save_arrays(
            asset_file(directory, dataset.asset),
            {
                "days_ord": np.array(
                    [day.toordinal() for day in series.days], dtype=np.int64
                ),
                "returns": np.asarray(series.returns, dtype=float),
                "realized_variance": np.asarray(series.realized_variance, dtype=float),
                "range_variance": np.asarray(series.range_variance, dtype=float),
                "ohlcva": np.asarray(dataset.ohlcva.values, dtype=float),
            },
        )
        assets.append(
            {
                "asset": dataset.asset,
                "days": len(series),
                "first_day": series.days[0].isoformat(),
                "last_day": series.days[-1].isoformat(),
                "data_snapshot": dataset.data_snapshot,
                "ohlcva_sha256": ohlcva_digest(dataset.ohlcva.values),
            }
        )
    champion_map: dict[str, dict[str, dict[str, str]]] = {}
    for record in champions:
        champion_map.setdefault(record.asset, {})[str(record.horizon_days)] = {
            "model": record.model,
            "created_at": record.created_at,
        }
    meta = {
        "snapshot_version": SNAPSHOT_VERSION,
        "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "end_day": None if end_day is None else end_day.isoformat(),
        "core_min_days": CORE_MIN_DAYS,
        "assets": assets,
        "excluded_assets": dict(sorted(excluded.items())),
        "db_active_champions": champion_map,
    }
    write_json(directory / META_FILE, meta)
    return meta


def load_snapshot(directory: Path) -> tuple[dict[str, object], dict[str, AssetDataset]]:
    meta_path = directory / META_FILE
    if not meta_path.is_file():
        raise FmEvalError(f"snapshot meta file is missing in {directory.name}")
    meta = read_json(meta_path)
    version = meta.get("snapshot_version") if isinstance(meta, dict) else None
    if isinstance(version, bool) or version != SNAPSHOT_VERSION:
        raise FmEvalError("snapshot version is not supported")
    datasets: dict[str, AssetDataset] = {}
    for entry in meta.get("assets", []):
        asset = safe_asset(str(entry["asset"]))
        arrays = load_arrays(asset_file(directory, asset))
        days = tuple(date.fromordinal(int(value)) for value in arrays["days_ord"])
        series = DailySeries(
            asset,
            days,
            np.asarray(arrays["returns"], dtype=float),
            np.asarray(arrays["realized_variance"], dtype=float),
            np.asarray(arrays["range_variance"], dtype=float),
        )
        values = np.asarray(arrays["ohlcva"], dtype=float)
        if values.shape != (len(days), 6):
            raise FmEvalError(f"{asset}: OHLCVA array does not match the daily series")
        if not valid_ohlcva(values):
            raise FmEvalError(
                f"{asset}: OHLCVA values violate the daily bar invariants"
            )
        expected_ohlcva = entry.get("ohlcva_sha256")
        if expected_ohlcva is not None and expected_ohlcva != ohlcva_digest(values):
            raise FmEvalError(f"{asset}: OHLCVA hash does not match meta.json")
        snapshot = series.snapshot_hash().hex()
        if snapshot != entry.get("data_snapshot"):
            raise FmEvalError(f"{asset}: snapshot hash does not match meta.json")
        datasets[asset] = AssetDataset(
            asset, series, DailyOhlcv(days, values), snapshot
        )
    if not datasets:
        raise FmEvalError("snapshot has no assets")
    return meta, datasets
