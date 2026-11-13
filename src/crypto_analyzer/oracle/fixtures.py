"""
Generator fixture ledger untuk differential test Rust (zeNitH-BE/spec/fixtures/).

    uv run python -m crypto_analyzer.oracle.fixtures <path-keluaran.json>

Tiap kasus = daftar event + state yang diharapkan dari replay (atau null kalau
riwayatnya harus DITOLAK). Riwayat dibuat dari seed, jadi semua angka karangan
dan file bisa dibuat ulang persis sama.
"""
import json
import random
import sys
from decimal import ROUND_DOWN, Decimal as D

from .ledger import QTY_PLACES, USD_PLACES, Event, LedgerError, replay, trade

COINS = ('AAA', 'BBB', 'CCC')
STEPS = 60
FIXTURE_SEEDS = range(12)
OPS = ('deposit', 'withdraw', 'buy', 'buy', 'sell', 'sell_all', 'loss', 'profit')


def down(value, places):
    return value.quantize(D(1).scaleb(-places), rounding=ROUND_DOWN)


def random_event(seq, state, rng, extras=False):
    """
    Satu event acak menurut state saat ini, atau None. extras=True menambah fee
    dan REVERSAL, yang tidak dikenal tracker lama.
    """
    coin = rng.choice(COINS)
    held = state.positions[coin].qty if coin in state.positions else D(0)
    price = D(rng.randint(5000, 2000000)).scaleb(-4)        # 0.5 .. 200
    part = D(rng.randint(10, 100)).scaleb(-2)               # 0.10 .. 1.00
    op = rng.choice(OPS + ('reversal',) if extras else OPS)
    fee = D(rng.randint(0, 500)).scaleb(-4) if extras else D(0)

    if op == 'deposit':
        return Event(seq, 'DEPOSIT', D(rng.randint(100, 50000)).scaleb(-2))
    if op == 'profit':
        return Event(seq, 'PROFIT', D(rng.randint(1, 2000)).scaleb(-2), note='uji')
    if op == 'reversal':
        return Event(seq, 'REVERSAL', note='uji', reverses_seq=rng.randint(1, seq - 1))
    if op == 'withdraw' and state.cash > 1:
        return Event(seq, 'WITHDRAW', down(state.cash * part, 2))
    if op == 'loss' and state.cash > 1:
        return Event(seq, 'LOSS', down(state.cash * part / 10, 2), note='uji')
    if op == 'buy' and state.cash > 1:
        return trade(seq, 'BUY', coin, down(state.cash * part / 2 / price, 6), price, fee)
    if op == 'sell' and held > 0:
        return trade(seq, 'SELL', coin, down(held * part, 6), price, fee)
    if op == 'sell_all' and held > 0:
        return trade(seq, 'SELL', coin, held, price, fee)
    return None


def random_history(seed, extras=False):
    rng = random.Random(seed)
    events = [Event(1, 'DEPOSIT', D('1000'))]
    for _ in range(STEPS):
        e = random_event(len(events) + 1, replay(events), rng, extras)
        if e is None:
            continue
        try:
            replay(events + [e])        # kandidat yang tidak sah dibuang
        except LedgerError:
            continue
        events.append(e)
    return events


def _invalid_cases():
    dep = Event(1, 'DEPOSIT', D('100'))
    buy = trade(2, 'BUY', 'AAA', D('1'), D('10'))
    return {
        'seq-berlubang': [dep, Event(3, 'DEPOSIT', D('1'))],
        'tarik-melebihi-kas': [dep, Event(2, 'WITHDRAW', D('100.00000001'))],
        'beli-melebihi-kas-karena-fee': [dep, trade(2, 'BUY', 'AAA', D('10'), D('10'), D('0.01'))],
        'jual-melebihi-posisi': [dep, buy, trade(3, 'SELL', 'AAA', D('1.000000000000000001'), D('10'))],
        'loss-tanpa-note': [dep, Event(2, 'LOSS', D('1'))],
        'amount-bukan-qty-kali-harga': [dep, Event(2, 'BUY', D('9'), 'AAA', D('1'), D('10'))],
        'reverse-dua-kali': [dep, buy, Event(3, 'REVERSAL', note='x', reverses_seq=2),
                             Event(4, 'REVERSAL', note='x', reverses_seq=2)],
        'reverse-sebuah-reversal': [dep, buy, Event(3, 'REVERSAL', note='x', reverses_seq=2),
                                    Event(4, 'REVERSAL', note='x', reverses_seq=3)],
        'reversal-membuat-riwayat-mustahil': [dep, buy, Event(3, 'REVERSAL', note='x', reverses_seq=1)],
    }


def _fixed(value, places):
    return None if value is None else f'{value:.{places}f}'


def _event_json(e):
    return {'seq': e.seq, 'type': e.type, 'asset': e.asset,
            'quantity': _fixed(e.quantity, QTY_PLACES),
            'price_usd': _fixed(e.price_usd, USD_PLACES),
            'amount_usd': _fixed(e.amount_usd, USD_PLACES),
            'fee_usd': _fixed(e.fee_usd, USD_PLACES),
            'note': e.note, 'reverses_seq': e.reverses_seq}


def _state_json(s):
    return {'cash': _fixed(s.cash, USD_PLACES),
            'capital': _fixed(s.capital, USD_PLACES),
            'realized_pnl': _fixed(s.realized_pnl, USD_PLACES),
            'positions': {a: {'quantity': _fixed(p.qty, QTY_PLACES),
                              'cost': _fixed(p.cost, USD_PLACES)}
                          for a, p in sorted(s.positions.items())}}


def build() -> dict:
    cases = []
    for seed in FIXTURE_SEEDS:
        events = random_history(seed, extras=True)
        cases.append({'name': f'acak-{seed}', 'events': [_event_json(e) for e in events],
                      'expected': _state_json(replay(events))})
    for name, events in _invalid_cases().items():
        cases.append({'name': f'ditolak-{name}', 'events': [_event_json(e) for e in events],
                      'expected': None})
    return {'ledger_version': 1, 'cases': cases}


if __name__ == '__main__':
    with open(sys.argv[1], 'w', encoding='utf-8', newline='\n') as f:
        json.dump(build(), f, ensure_ascii=False, indent=1)
        f.write('\n')
