import json
import random
import sys
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_DOWN, Decimal as D

import requests

from .ledger import Event, replay, trade

START_DAY = date(2026, 6, 1)
END_DAY = date(2026, 11, 30)
SEED = 2026
SOURCE = 'manual'
FEE_RATE = D('0.001')
INITIAL_DEPOSIT = D('10000')
INITIAL_WEIGHTS = {
    'BTC': D('0.35'),
    'ETH': D('0.20'),
    'SOL': D('0.10'),
    'BNB': D('0.05'),
    'LINK': D('0.05'),
    'AVAX': D('0.05'),
    'DOGE': D('0.03'),
    'USDC': D('0.07'),
}
ASSETS = tuple(INITIAL_WEIGHTS)
QUANTITY_PLACES = {'BTC': 6, 'ETH': 5, 'SOL': 3, 'BNB': 4, 'LINK': 2, 'AVAX': 2, 'DOGE': 0, 'USDC': 2}
MONTHLY_SPLIT = {'BTC': D('0.5'), 'ETH': D('0.3'), 'SOL': D('0.2')}
SWING_ASSETS = ('SOL', 'BNB', 'LINK', 'AVAX', 'DOGE')
DUPLICATE_MONTH = 8
KLINES_URL = 'https://api.binance.com/api/v3/klines'
DAY_MS = 86_400_000


def down(value, places):
    return value.quantize(D(1).scaleb(-places), rounding=ROUND_DOWN)


def text(value):
    return None if value is None else format(value, 'f')


class DemoLedger:
    def __init__(self, closes, rng):
        self.closes = closes
        self.rng = rng
        self.events = []
        self.records = []
        self.day = START_DAY
        self.slot = 0

    def state(self):
        return replay(self.events)

    def moment(self):
        hour = 1 + 2 * self.slot
        self.slot += 1
        return datetime.combine(self.day, time(hour, self.rng.randint(0, 59)), tzinfo=timezone.utc)

    def append(self, event, reverses_index=None):
        candidate = self.events + [event]
        replay(candidate)
        self.events = candidate
        self.records.append({
            'event_type': event.type,
            'asset': event.asset,
            'quantity': text(event.quantity),
            'price_usd': text(event.price_usd),
            'amount_usd': text(event.amount_usd),
            'fee_usd': text(event.fee_usd),
            'note': event.note,
            'reverses_index': reverses_index,
            'occurred_at': self.moment().strftime('%Y-%m-%dT%H:%M:%SZ'),
            'source': SOURCE,
        })
        return len(self.records) - 1

    def next_seq(self):
        return len(self.events) + 1

    def cash(self):
        return self.state().cash

    def deposit(self, amount):
        self.append(Event(self.next_seq(), 'DEPOSIT', amount))

    def withdraw(self, amount):
        self.append(Event(self.next_seq(), 'WITHDRAW', amount))

    def profit(self, amount, note):
        self.append(Event(self.next_seq(), 'PROFIT', amount, note=note))

    def buy(self, asset, budget):
        price = self.closes[asset][self.day]
        quantity = down(budget / price, QUANTITY_PLACES[asset])
        if quantity <= 0:
            return None
        event = trade(self.next_seq(), 'BUY', asset, quantity, price)
        fee = down(event.amount_usd * FEE_RATE, 2)
        if event.amount_usd + fee > self.cash():
            return None
        return self.append(trade(self.next_seq(), 'BUY', asset, quantity, price, fee))

    def sell(self, asset, part):
        position = self.state().positions.get(asset)
        if position is None:
            return None
        quantity = down(position.qty * part, QUANTITY_PLACES[asset])
        if quantity <= 0:
            return None
        price = self.closes[asset][self.day]
        event = trade(self.next_seq(), 'SELL', asset, quantity, price)
        fee = down(event.amount_usd * FEE_RATE, 2)
        return self.append(trade(self.next_seq(), 'SELL', asset, quantity, price, fee))

    def reverse(self, target_index, note):
        target_seq = target_index + 1
        self.append(Event(self.next_seq(), 'REVERSAL', note=note, reverses_seq=target_seq), target_index)

    def swing(self):
        asset = self.rng.choice(SWING_ASSETS)
        position = self.state().positions.get(asset)
        if position is None:
            return
        average = position.cost / position.qty
        price = self.closes[asset][self.day]
        if price > average * D('1.10'):
            self.sell(asset, D(self.rng.randint(25, 50)).scaleb(-2))
        elif price < average * D('0.90'):
            self.buy(asset, min(self.cash() * D('0.3'), D(400)))


def build_records(closes, seed=SEED):
    rng = random.Random(seed)
    ledger = DemoLedger(closes, rng)
    day = START_DAY
    while day <= END_DAY:
        ledger.day = day
        ledger.slot = 0
        if day == START_DAY:
            ledger.deposit(INITIAL_DEPOSIT)
            for asset, weight in INITIAL_WEIGHTS.items():
                ledger.buy(asset, INITIAL_DEPOSIT * weight)
        elif day.day == 1:
            amount = D(rng.randint(10, 30) * 50)
            ledger.deposit(amount)
            if day.month == DUPLICATE_MONTH:
                duplicate = ledger.buy('BTC', amount * D('0.9') * MONTHLY_SPLIT['BTC'])
                ledger.reverse(duplicate, 'Duplicate entry')
            for asset, share in MONTHLY_SPLIT.items():
                ledger.buy(asset, amount * D('0.9') * share)
        elif day.day == 15 and day.month in (9, 11):
            ledger.profit(D(rng.randint(1200, 2600)).scaleb(-2), 'Staking reward')
        elif day == date(2026, 10, 20):
            ledger.withdraw(min(D(600), down(ledger.cash() / 2, 2)))
        elif day.weekday() in (0, 3) and rng.random() < 0.7:
            ledger.swing()
        day += timedelta(days=1)
    return ledger.records


def fetch_daily_closes(asset, session):
    start = datetime.combine(START_DAY, time(0), tzinfo=timezone.utc)
    end = datetime.combine(END_DAY, time(0), tzinfo=timezone.utc)
    response = session.get(KLINES_URL, params={
        'symbol': f'{asset}USDT',
        'interval': '1d',
        'startTime': int(start.timestamp() * 1000),
        'endTime': int(end.timestamp() * 1000) + DAY_MS - 1,
        'limit': 1000,
    }, timeout=30)
    response.raise_for_status()
    closes = {
        datetime.fromtimestamp(row[0] / 1000, tz=timezone.utc).date(): D(row[4])
        for row in response.json()
    }
    missing = (END_DAY - START_DAY).days + 1 - len(closes)
    if missing:
        raise ValueError(f'{asset}: {missing} close harian tidak ada')
    return closes


def main(path):
    with requests.Session() as session:
        closes = {asset: fetch_daily_closes(asset, session) for asset in ASSETS}
    with open(path, 'w', encoding='utf-8', newline='\n') as file:
        json.dump(build_records(closes), file, indent=1, ensure_ascii=False)
        file.write('\n')


if __name__ == '__main__':
    main(sys.argv[1])
