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
from dataclasses import replace
from decimal import ROUND_DOWN, Decimal as D
from fractions import Fraction

from .ledger import (QTY_PLACES, USD_PLACES, Event, LedgerError, replay, swap, trade,
                     usd)

COINS = ('AAA', 'BBB', 'CCC')
STEPS = 60
FIXTURE_SEEDS = range(12)
OPS = ('deposit', 'withdraw', 'buy', 'buy', 'sell', 'sell_all', 'loss', 'profit')
V2_OPS = ('fiat_buy', 'fiat_sell', 'airdrop', 'coin_loss')
V2_FIXTURE_SEEDS = range(100, 108)
V3_OPS = ('swap', 'swap', 'swap_all')
V3_FIXTURE_SEEDS = range(200, 208)
LEDGER_VERSIONS = (1, 2, 3)


def down(value, places):
    return value.quantize(D(1).scaleb(-places), rounding=ROUND_DOWN)


def _random_swap(seq, coin, quantity, price, fee, rng):
    to_coin = rng.choice([other for other in COINS if other != coin])
    to_price = D(rng.randint(5000, 2000000)).scaleb(-4)
    amount = usd(Fraction(quantity) * Fraction(price))
    to_quantity = down((amount - fee) / to_price, 6) if amount > fee else D(0)
    if amount <= 0 or to_quantity <= 0:
        return None
    return swap(seq, coin, quantity, to_coin, to_quantity, amount, fee)


def random_event(seq, state, rng, extras=False, v2_types=False, v3_types=False):
    """
    Satu event acak menurut state saat ini, atau None. extras=True menambah fee
    dan REVERSAL, yang tidak dikenal tracker lama.
    """
    coin = rng.choice(COINS)
    held = state.positions[coin].qty if coin in state.positions else D(0)
    price = D(rng.randint(5000, 2000000)).scaleb(-4)        # 0.5 .. 200
    part = D(rng.randint(10, 100)).scaleb(-2)               # 0.10 .. 1.00
    ops = OPS + ('reversal',) if extras else OPS
    ops = ops + V2_OPS if v2_types else ops
    op = rng.choice(ops + V3_OPS if v3_types else ops)
    fee = D(rng.randint(0, 500)).scaleb(-4) if extras else D(0)

    if op == 'swap' and held > 0:
        return _random_swap(seq, coin, down(held * part, 6), price, fee, rng)
    if op == 'swap_all' and held > 0:
        return _random_swap(seq, coin, held, price, fee, rng)

    if op == 'fiat_buy':
        return trade(seq, 'FIAT_BUY', coin, D(rng.randint(1, 200000)).scaleb(-4), price, fee)
    if op == 'airdrop':
        airdrop = trade(seq, 'AIRDROP', coin, D(rng.randint(1, 100000)).scaleb(-4), price)
        return replace(airdrop, note='uji')
    if op == 'fiat_sell' and held > 0:
        return trade(seq, 'FIAT_SELL', coin, down(held * part, 6), price, fee)
    if op == 'coin_loss' and held > 0:
        return replace(trade(seq, 'COIN_LOSS', coin, down(held * part, 6), price), note='uji')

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


def random_history(seed, extras=False, v2_types=False, v3_types=False):
    rng = random.Random(seed)
    events = [Event(1, 'DEPOSIT', D('1000'))]
    for _ in range(STEPS):
        e = random_event(len(events) + 1, replay(events), rng, extras, v2_types, v3_types)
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


def _v2_example_history():
    return [
        Event(1, 'DEPOSIT', D('100')),
        trade(2, 'FIAT_BUY', 'AAA', D('3'), D('20'), D('0.5')),
        replace(trade(3, 'AIRDROP', 'BBB', D('7'), D('1.25')), note='airdrop uji'),
        trade(4, 'FIAT_SELL', 'AAA', D('1'), D('30'), D('0.25')),
        replace(trade(5, 'COIN_LOSS', 'AAA', D('0.5'), D('28')), note='hilang uji'),
        replace(trade(6, 'COIN_LOSS', 'BBB', D('7'), D('1')), note='hilang semua uji'),
    ]


def _v2_invalid_cases():
    dep = Event(1, 'DEPOSIT', D('100'))
    fiat_buy = trade(2, 'FIAT_BUY', 'AAA', D('1'), D('10'))
    return {
        'airdrop-tanpa-note': [dep, trade(2, 'AIRDROP', 'AAA', D('1'), D('10'))],
        'airdrop-dengan-fee': [dep, replace(trade(2, 'AIRDROP', 'AAA', D('1'), D('10'), D('0.01')),
                                            note='x')],
        'coin-loss-tanpa-note': [dep, fiat_buy, trade(3, 'COIN_LOSS', 'AAA', D('1'), D('10'))],
        'coin-loss-melebihi-posisi': [dep, fiat_buy, replace(
            trade(3, 'COIN_LOSS', 'AAA', D('1.000000000000000001'), D('10')), note='x')],
        'fiat-sell-melebihi-posisi': [dep, fiat_buy,
                                      trade(3, 'FIAT_SELL', 'AAA', D('2'), D('10'))],
        'fiat-sell-fee-melebihi-amount': [dep, fiat_buy,
                                          trade(3, 'FIAT_SELL', 'AAA', D('0.1'), D('10'), D('2'))],
        'fiat-buy-amount-bukan-qty-kali-harga': [dep, Event(2, 'FIAT_BUY', D('9'), 'AAA',
                                                            D('1'), D('10'))],
    }


def _v3_opening():
    return [Event(1, 'DEPOSIT', D(1000)), trade(2, 'BUY', 'ETH', D(1), D(1000))]


def _v3_example_histories():
    opening = _v3_opening()
    return {
        'v3-swap-penuh-dengan-fee': opening + [
            swap(3, 'ETH', D(1), 'BTC', D('0.01996'), D(1200), D('2.4'))],
        'v3-swap-penuh-tanpa-fee': opening + [
            swap(3, 'ETH', D(1), 'BTC', D('0.01996'), D(1200))],
        'v3-swap-parsial-ke-posisi-yang-ada': [
            Event(1, 'DEPOSIT', D(1000)),
            trade(2, 'BUY', 'ETH', D('0.3'), D(1000)),
            trade(3, 'BUY', 'BTC', D('0.004'), D(60000), D('0.12')),
            swap(4, 'ETH', D('0.1'), 'BTC', D('0.0018'), D('108.33'), D('0.1'),
                 note='konversi parsial uji'),
        ],
        'v3-swap-berantai': opening + [
            swap(3, 'ETH', D(1), 'BBB', D(400), D(1100), D('1.1')),
            swap(4, 'BBB', D(150), 'CCC', D('33.333333333333333333'), D('420.12345678'),
                 D('0.42012345')),
            swap(5, 'CCC', D('33.333333333333333333'), 'ETH', D('0.35'), D(430)),
        ],
        'v3-swap-unicode': opening + [
            swap(3, 'ETH', D('0.5'), '牛来', D(2500), D(650), D('0.65'), note='aset 牛来 uji')],
        'v3-reversal-atas-swap': opening + [
            swap(3, 'ETH', D(1), 'BTC', D('0.01996'), D(1200), D('2.4')),
            Event(4, 'REVERSAL', note='swap salah input', reverses_seq=3),
        ],
        'v3-swap-lalu-jual-tujuan': opening + [
            swap(3, 'ETH', D(1), 'BTC', D('0.01996'), D(1200), D('2.4')),
            trade(4, 'SELL', 'BTC', D('0.00998'), D(65000), D('0.65')),
        ],
    }


def _v3_invalid_cases():
    opening = _v3_opening()
    good = swap(3, 'ETH', D(1), 'BTC', D('0.01996'), D(1200), D('2.4'))
    return {
        'swap-aset-sama': opening + [replace(good, to_asset='ETH')],
        'swap-asal-usdt': opening + [replace(good, asset='USDT')],
        'swap-tujuan-usdt': opening + [replace(good, to_asset='USDT')],
        'swap-melebihi-posisi': opening + [replace(good, quantity=D('1.000000000000000001'))],
        'swap-aset-asal-tidak-dipegang': opening + [replace(good, asset='CCC')],
        'swap-fee-sama-dengan-amount': opening + [replace(good, fee_usd=D(1200))],
        'swap-fee-melebihi-amount': opening + [replace(good, fee_usd=D('1200.00000001'))],
        'swap-fee-negatif': opening + [replace(good, fee_usd=D('-0.01'))],
        'swap-dengan-price-usd': opening + [replace(good, price_usd=D(1200))],
        'swap-tanpa-to-asset': opening + [replace(good, to_asset=None)],
        'swap-tanpa-to-quantity': opening + [replace(good, to_quantity=None)],
        'swap-to-quantity-nol': opening + [replace(good, to_quantity=D(0))],
        'swap-to-quantity-lebih-18-desimal': opening + [
            replace(good, to_quantity=D('0.0199600000000000001'))],
        'swap-amount-nol': opening + [replace(good, amount_usd=D(0), fee_usd=D(0))],
        'swap-dengan-reverses-seq': opening + [replace(good, reverses_seq=1)],
        'buy-dengan-to-asset': [Event(1, 'DEPOSIT', D(1000)),
                                replace(trade(2, 'BUY', 'ETH', D(1), D(1000)),
                                        to_asset='BTC')],
        'deposit-dengan-to-quantity': [replace(Event(1, 'DEPOSIT', D(1000)),
                                               to_quantity=D(1))],
        'reversal-swap-membuat-riwayat-mustahil': opening + [
            good,
            trade(4, 'SELL', 'BTC', D('0.01996'), D(65000)),
            Event(5, 'REVERSAL', note='x', reverses_seq=3),
        ],
    }


def _fixed(value, places):
    if value is None:
        return None
    text = format(value, 'f')
    fraction = text.partition('.')[2].rstrip('0')
    return f'{value:.{places}f}' if len(fraction) <= places else text


def _event_json(e):
    data = {'seq': e.seq, 'type': e.type, 'asset': e.asset,
            'quantity': _fixed(e.quantity, QTY_PLACES),
            'price_usd': _fixed(e.price_usd, USD_PLACES),
            'amount_usd': _fixed(e.amount_usd, USD_PLACES),
            'fee_usd': _fixed(e.fee_usd, USD_PLACES),
            'note': e.note, 'reverses_seq': e.reverses_seq}
    if e.to_asset is not None or e.to_quantity is not None:
        data['to_asset'] = e.to_asset
        data['to_quantity'] = _fixed(e.to_quantity, QTY_PLACES)
    return data


def _state_json(s):
    return {'cash': _fixed(s.cash, USD_PLACES),
            'capital': _fixed(s.capital, USD_PLACES),
            'realized_pnl': _fixed(s.realized_pnl, USD_PLACES),
            'positions': {a: {'quantity': _fixed(p.qty, QTY_PLACES),
                              'cost': _fixed(p.cost, USD_PLACES)}
                          for a, p in sorted(s.positions.items())}}


def _valid_case(name, events):
    return {'name': name, 'events': [_event_json(e) for e in events],
            'expected': _state_json(replay(events))}


def _rejected_case(name, events):
    return {'name': f'ditolak-{name}', 'events': [_event_json(e) for e in events],
            'expected': None}


def build(ledger_version=2) -> dict:
    if type(ledger_version) is not int or ledger_version not in LEDGER_VERSIONS:
        raise ValueError(f'ledger_version {ledger_version!r} tidak dikenal')
    cases =[_valid_case(f'acak-{seed}', random_history(seed, extras=True))
             for seed in FIXTURE_SEEDS]
    cases += [_rejected_case(name, events) for name, events in _invalid_cases().items()]
    if ledger_version >= 2:
        cases += [_valid_case(f'v2-acak-{seed}', random_history(seed, extras=True, v2_types=True))
                  for seed in V2_FIXTURE_SEEDS]
        cases.append(_valid_case('v2-contoh-keempat-tipe', _v2_example_history()))
        cases += [_rejected_case(name, events) for name, events in _v2_invalid_cases().items()]
    if ledger_version >= 3:
        cases += [_valid_case(f'v3-acak-{seed}',
                              random_history(seed, extras=True, v2_types=True, v3_types=True))
                  for seed in V3_FIXTURE_SEEDS]
        cases += [_valid_case(name, events) for name, events in _v3_example_histories().items()]
        cases += [_rejected_case(name, events) for name, events in _v3_invalid_cases().items()]
    return {'ledger_version': ledger_version, 'cases': cases}


if __name__ == '__main__':
    version = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    with open(sys.argv[1], 'w', encoding='utf-8', newline='\n') as f:
        json.dump(build(version), f, ensure_ascii=False, indent=1)
        f.write('\n')
