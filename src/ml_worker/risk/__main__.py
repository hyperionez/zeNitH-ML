import argparse
import logging
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime

from ml_worker.risk.history import (
    BinanceKlineSource,
    HistoryError,
    backfill_asset,
    create_http_client,
    validate_asset,
)
from ml_worker.risk.store import HistoryStoreError, PostgresHistoryStore

EXIT_OK = 0
EXIT_ASSET_FAILED = 1
EXIT_ABORTED = 2

logger = logging.getLogger("ml_worker.risk")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        assets = sorted({validate_asset(asset) for asset in arguments.asset})
    except HistoryError as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    try:
        store = PostgresHistoryStore.connect(os.environ.get("ML_DATABASE_URL", ""))
    except HistoryStoreError as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    failed = 0
    try:
        with create_http_client() as client:
            source = BinanceKlineSource(client)
            for asset in assets:
                try:
                    report = backfill_asset(
                        asset, source, store, lambda: datetime.now(UTC)
                    )
                except (HistoryError, HistoryStoreError) as error:
                    failed += 1
                    logger.error("%s: %s", asset, error)
                    continue
                logger.info(
                    "%s: %d new hours (%s .. %s)",
                    report.asset,
                    report.inserted,
                    report.first_hour,
                    report.last_hour,
                )
    finally:
        store.close()
    return EXIT_ASSET_FAILED if failed else EXIT_OK


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ml-worker-history",
        description="Backfill hourly Binance klines into price_history_1h.",
    )
    parser.add_argument(
        "--asset",
        action="append",
        required=True,
        help="asset symbol such as BTC; repeat for more assets",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
