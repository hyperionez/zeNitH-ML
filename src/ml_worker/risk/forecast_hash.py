import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from uuid import UUID

from Crypto.Hash import keccak as keccak_hash

FORECAST_STREAM = 1
FORECAST_HASH_VERSION_V1 = 1
FORECAST_DECIMAL_PLACES = 12
GENESIS = bytes(32)
LEAF_PREFIX = b"\x00"
ASSET_PATTERN = re.compile(r"[A-Z0-9]{1,20}")
TOKEN_PATTERN = re.compile(r"[a-z0-9_]{1,32}")


class ForecastHashError(ValueError):
    pass


@dataclass(frozen=True)
class ForecastRecord:
    seq: int
    forecast_id: UUID
    created_at: datetime
    model_run_id: UUID
    asset: str
    target: str
    value: Decimal | str
    valid_from: datetime
    valid_to: datetime


def keccak(data: bytes) -> bytes:
    return keccak_hash.new(digest_bits=256, data=data).digest()


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        raise ForecastHashError("timestamps must be timezone aware")
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _decimal_text(value: Decimal) -> str:
    try:
        valid = (
            value.is_finite()
            and not value.is_signed()
            and value == round(value, FORECAST_DECIMAL_PLACES)
        )
    except InvalidOperation:
        valid = False
    if not valid:
        raise ForecastHashError(f"value is not a non-negative 12-place decimal: {value!r}")
    return f"{value:.{FORECAST_DECIMAL_PLACES}f}"


def canonical_forecast_payload(
    record: ForecastRecord, hash_version: int = FORECAST_HASH_VERSION_V1
) -> bytes:
    if hash_version != FORECAST_HASH_VERSION_V1:
        raise ForecastHashError(f"hash_version {hash_version} is not supported")
    if type(record.seq) is not int or record.seq < 1:
        raise ForecastHashError("seq must be a positive integer")
    if not ASSET_PATTERN.fullmatch(record.asset):
        raise ForecastHashError("asset is not valid")
    if not TOKEN_PATTERN.fullmatch(record.target):
        raise ForecastHashError("target is not valid")
    if record.valid_from >= record.valid_to:
        raise ForecastHashError("valid_from must precede valid_to")
    if isinstance(record.value, Decimal):
        value = _decimal_text(record.value)
    elif isinstance(record.value, str) and TOKEN_PATTERN.fullmatch(record.value):
        value = record.value
    else:
        raise ForecastHashError("value is not a decimal or label")
    payload = {
        "asset": record.asset,
        "created_at": _timestamp(record.created_at),
        "forecast_id": str(record.forecast_id),
        "model_run_id": str(record.model_run_id),
        "seq": record.seq,
        "stream": FORECAST_STREAM,
        "target": record.target,
        "v": hash_version,
        "valid_from": _timestamp(record.valid_from),
        "valid_to": _timestamp(record.valid_to),
        "value": value,
    }
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def leaf_hash(salt: bytes, payload: bytes) -> bytes:
    if len(salt) != 32:
        raise ForecastHashError("salt must be 32 bytes")
    return keccak(LEAF_PREFIX + salt + payload)


def chain_hash(previous: bytes, leaf: bytes) -> bytes:
    return keccak(previous + leaf)
