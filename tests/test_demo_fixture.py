import json
import random
from datetime import timedelta
from decimal import Decimal as D

from crypto_analyzer.oracle.demo_fixture import ASSETS, END_DAY, START_DAY, build_records
from crypto_analyzer.oracle.ledger import Event, replay


def synthetic_closes(seed=7):
    rng = random.Random(seed)
    closes = {}
    for index, asset in enumerate(ASSETS):
        price = D(10) ** (4 - index)
        series = {}
        day = START_DAY
        while day <= END_DAY:
            price = (price * D(1000 + rng.randint(-60, 60)) / 1000).quantize(D('0.0001'))
            series[day] = D(1) if asset == 'USDC' else price
            day += timedelta(days=1)
        closes[asset] = series
    return closes


def to_events(records):
    def decimal(value):
        return None if value is None else D(value)

    return [
        Event(
            seq=index + 1,
            type=record['event_type'],
            amount_usd=D(record['amount_usd']),
            asset=record['asset'],
            quantity=decimal(record['quantity']),
            price_usd=decimal(record['price_usd']),
            fee_usd=D(record['fee_usd']),
            note=record['note'],
            reverses_seq=None if record['reverses_index'] is None else record['reverses_index'] + 1,
        )
        for index, record in enumerate(records)
    ]


def test_same_seed_gives_identical_json():
    closes = synthetic_closes()
    first = json.dumps(build_records(closes))
    assert first == json.dumps(build_records(closes))


def test_history_replays_and_covers_the_demo_story():
    closes = synthetic_closes()
    records = build_records(closes)
    state = replay(to_events(records))
    types = {record['event_type'] for record in records}
    bought = {record['asset'] for record in records if record['event_type'] == 'BUY'}
    assert 40 <= len(records) <= 90
    assert {'DEPOSIT', 'BUY', 'SELL', 'PROFIT', 'WITHDRAW', 'REVERSAL'} <= types
    assert bought == set(ASSETS)
    assert state.cash >= 0


def test_trades_use_that_day_close_and_time_moves_forward():
    closes = synthetic_closes()
    records = build_records(closes)
    moments = [record['occurred_at'] for record in records]
    assert moments == sorted(moments)
    for record in records:
        if record['event_type'] in ('BUY', 'SELL'):
            day = START_DAY.fromisoformat(record['occurred_at'][:10])
            assert D(record['price_usd']) == closes[record['asset']][day]


def test_reversal_points_back_to_the_duplicate_buy():
    records = build_records(synthetic_closes())
    reversals = [(index, record) for index, record in enumerate(records) if record['event_type'] == 'REVERSAL']
    assert len(reversals) == 1
    index, reversal = reversals[0]
    target = reversal['reverses_index']
    assert target < index
    assert records[target]['event_type'] == 'BUY'
    assert reversal['note']
