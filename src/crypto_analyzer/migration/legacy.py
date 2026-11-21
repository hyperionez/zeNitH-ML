import argparse
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Literal

from ..oracle.fixtures import _fixed
from ..oracle.ledger import (QTY_PLACES, USD_PLACES, ZERO, Event, LedgerError, Position,
                             replay, trade, usd)
from ..portofolio.tracker import PortofolioTracker
from ..utils.validators import DUST_THRESHOLD

CASH_SYMBOL = PortofolioTracker.CASH_SYMBOL
SOURCE = 'legacy'
LEGACY_TIMEZONE = timezone(timedelta(hours=7))
PAIR_MAX_TIME_GAP = timedelta(days=1)
PAIR_MAX_VALUE_GAP = Decimal('0.01')
DUST_QUANTITY = Decimal(str(DUST_THRESHOLD))
MATCH_TOLERANCE_USD = Decimal('0.01')
RECONCILIATION_NOTE = 'selisih rekonsiliasi era lama'
EVENTS_FILE = 'legacy-events.json'
REPORT_FILE = 'migration-report.json'
MAX_BOOK_BYTES = 50 * 1024 * 1024

CASH_ROW_RULES = {
    'DEPOSIT': ('DEPOSIT', 'deposit'),
    'WITHDRAW': ('WITHDRAW', 'withdraw'),
    'LOSS': ('LOSS', 'loss'),
    'PROFIT': ('PROFIT', 'profit'),
    'BUY': ('DEPOSIT', 'old-usdt-deposit'),
    'SELL': ('WITHDRAW', 'old-usdt-withdraw'),
}
COIN_ROW_RULES = {
    ('BUY', None): ('FIAT_BUY', 'old-unpaired-buy'),
    ('SELL', None): ('FIAT_SELL', 'old-unpaired-sell'),
    ('BUY', True): ('BUY', 'new-buy'),
    ('SELL', True): ('SELL', 'new-sell'),
    ('BUY', False): ('FIAT_BUY', 'new-fiat-buy'),
    ('SELL', False): ('FIAT_SELL', 'new-fiat-sell'),
    ('DEPOSIT', None): ('FIAT_BUY', 'coin-deposit'),
    ('PROFIT', None): ('AIRDROP', 'airdrop'),
}
PAIRED_RULES = {'BUY': ('BUY', 'old-paired-buy'), 'SELL': ('SELL', 'old-paired-sell')}
MANUAL_PAIRED_RULES = {'BUY': ('BUY', 'manual-paired-buy'), 'SELL': ('SELL', 'manual-paired-sell')}
DIFFERENCE_MODES = ('fee', 'coin_value')
OPPOSITE_DIRECTION = {'BUY': 'SELL', 'SELL': 'BUY'}
CASH_INFLOW_FIRST, TRADES_IN_ROW_ORDER, CASH_OUTFLOW_LAST = 0, 1, 2
SAME_TIME_ORDER = {'DEPOSIT': CASH_INFLOW_FIRST, 'PROFIT': CASH_INFLOW_FIRST,
                   'WITHDRAW': CASH_OUTFLOW_LAST, 'LOSS': CASH_OUTFLOW_LAST}
ADDS_TO_POSITION = ('BUY', 'FIAT_BUY', 'AIRDROP')
RELEASES_FROM_POSITION = ('SELL', 'FIAT_SELL')


class MigrationError(ValueError):
    pass


@dataclass(frozen=True)
class LegacyRow:
    id: int
    occurred_at: datetime
    symbol: str
    type: str
    amount: Decimal
    price: Decimal
    settle_in_usdt: bool | None
    note: str | None

    @property
    def is_old_era(self):
        return self.settle_in_usdt is None

    @property
    def is_cash(self):
        return self.symbol == CASH_SYMBOL

    @property
    def value_usd(self):
        return self.amount if self.is_cash else self.amount * self.price


@dataclass(eq=False)
class Draft:
    event: Event
    rule: str
    rows: tuple
    target: 'Draft | None' = None


def to_decimal(value):
    return Decimal(str(value))


def parse_timestamp(text):
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=LEGACY_TIMEZONE)
    return moment.astimezone(timezone.utc)


def parse_book(book):
    return [LegacyRow(index, parse_timestamp(t['timestamp']), t['symbol'], t['type'],
                      to_decimal(t['amount']), to_decimal(t['price']),
                      t.get('settle_in_usdt'), t.get('note'))
            for index, t in enumerate(book['transactions'])]


def book_cash(book):
    return to_decimal(book['holdings'].get(CASH_SYMBOL, {}).get('amount', 0))


def is_pairable_coin_trade(row):
    return row.is_old_era and not row.is_cash and row.type in OPPOSITE_DIRECTION


def is_pairable_cash_row(row):
    return row.is_old_era and row.is_cash and row.type in OPPOSITE_DIRECTION


def manual_pairs(rows, pairings):
    by_id = {r.id: r for r in rows}
    used, pairs = set(), {}
    for pairing in pairings:
        coin_id, cash_id, mode = pairing.get('coin_row'), pairing.get('cash_row'), pairing.get('difference')
        label = f'pasangan manual #{coin_id}+#{cash_id}'
        coin, cash = by_id.get(coin_id), by_id.get(cash_id)
        if coin is None or cash is None:
            raise MigrationError(f'{label}: baris tidak ada')
        if not (is_pairable_coin_trade(coin) and is_pairable_cash_row(cash)
                and cash.type == OPPOSITE_DIRECTION[coin.type]):
            raise MigrationError(f'{label}: harus BUY/SELL koin era lama dengan baris USDT arah sebaliknya')
        if {coin_id, cash_id} & used:
            raise MigrationError(f'{label}: baris sudah dipakai pasangan lain')
        if mode not in DIFFERENCE_MODES:
            raise MigrationError(f'{label}: difference harus salah satu dari {DIFFERENCE_MODES}')
        used |= {coin_id, cash_id}
        pairs[coin_id] = (cash, mode)
    return pairs


def pair_rows(rows, taken=frozenset()):
    unpaired_cash = [r for r in rows if is_pairable_cash_row(r) and r.id not in taken]
    pairs = {}
    for coin in (r for r in rows if is_pairable_coin_trade(r) and r.id not in taken):
        candidates = [cash for cash in unpaired_cash
                      if cash.type == OPPOSITE_DIRECTION[coin.type]
                      and abs(cash.occurred_at - coin.occurred_at) <= PAIR_MAX_TIME_GAP
                      and abs(cash.value_usd - coin.value_usd) <= PAIR_MAX_VALUE_GAP * coin.value_usd]
        if candidates:
            closest = min(candidates, key=lambda cash: (abs(cash.value_usd - coin.value_usd),
                                                        abs(cash.occurred_at - coin.occurred_at),
                                                        cash.id))
            pairs[coin.id] = closest
            unpaired_cash.remove(closest)
    return pairs


def note_for(rule, rows, original_note=None):
    text = f"{rule} #{'+'.join(str(r.id) for r in rows)}"
    return f'{text}: {original_note}' if original_note else text


def cash_event(event_type, amount, note, occurred_at):
    return Event(0, event_type, usd(amount), note=note, occurred_at=occurred_at, source=SOURCE)


def coin_event(event_type, row, note):
    return replace(trade(0, event_type, row.symbol, round(row.amount, QTY_PLACES), usd(row.price)),
                   note=note, occurred_at=row.occurred_at, source=SOURCE)


def single_row_draft(row):
    if row.is_cash:
        mapping = CASH_ROW_RULES.get(row.type)
    else:
        settle = row.settle_in_usdt if row.type in OPPOSITE_DIRECTION else None
        mapping = COIN_ROW_RULES.get((row.type, settle))
    if mapping is None:
        raise MigrationError(f'baris lama #{row.id}: {row.type} {row.symbol} belum didukung migrasi')
    event_type, rule = mapping
    note = note_for(rule, [row], row.note)
    event = (cash_event(event_type, row.amount, note, row.occurred_at) if row.is_cash
             else coin_event(event_type, row, note))
    return Draft(event, rule, (row.id,))


def paired_draft(coin, cash):
    event_type, rule = PAIRED_RULES[coin.type]
    return Draft(coin_event(event_type, coin, note_for(rule, [coin, cash])), rule, (coin.id, cash.id))


def manual_paired_draft(coin, cash, mode):
    event_type, rule = MANUAL_PAIRED_RULES[coin.type]
    event = coin_event(event_type, coin, note_for(rule, [coin, cash]))
    if mode == 'fee':
        paid_over_value = usd(cash.value_usd) - event.amount_usd
        fee = paid_over_value if coin.type == 'BUY' else -paid_over_value
        if fee < 0:
            raise MigrationError(f'pasangan manual #{coin.id}+#{cash.id}: '
                                 'selisih USDT membuat fee negatif, pakai difference coin_value')
        event = replace(event, fee_usd=fee)
    return Draft(event, rule, (coin.id, cash.id))


def old_era_order(draft):
    same_minute = draft.event.occurred_at.replace(second=0, microsecond=0)
    return same_minute, SAME_TIME_ORDER.get(draft.event.type, TRADES_IN_ROW_ORDER), draft.rows[0]


def convert(rows, pairings=()):
    manual = manual_pairs(rows, pairings)
    manual_cash_ids = {cash.id for cash, _ in manual.values()}
    pairs = pair_rows(rows, set(manual) | manual_cash_ids)
    paired_cash_ids = {cash.id for cash in pairs.values()} | manual_cash_ids
    old_era, new_era = [], []
    for row in rows:
        if row.id in paired_cash_ids:
            continue
        if row.id in manual:
            draft = manual_paired_draft(row, *manual[row.id])
        elif row.id in pairs:
            draft = paired_draft(row, pairs[row.id])
        else:
            draft = single_row_draft(row)
        (old_era if row.is_old_era else new_era).append(draft)
    return sorted(old_era, key=old_era_order), new_era


def settle_dust_sells(drafts):
    held, adjusted = {}, 0
    for draft in drafts:
        event = draft.event
        if event.type in ADDS_TO_POSITION:
            held[event.asset] = held.get(event.asset, ZERO) + event.quantity
        elif event.type in RELEASES_FROM_POSITION:
            holding = held.get(event.asset, ZERO)
            if holding > 0 and event.quantity != holding and abs(event.quantity - holding) <= DUST_QUANTITY:
                draft.event = replace(event, quantity=holding,
                                      amount_usd=usd(Fraction(holding) * Fraction(event.price_usd)))
                adjusted += 1
            held[event.asset] = holding - draft.event.quantity
    return adjusted


def finalize(drafts):
    return [replace(d.event, seq=seq,
                    reverses_seq=drafts.index(d.target) + 1 if d.target else None)
            for seq, d in enumerate(drafts, start=1)]


def replay_drafts(drafts):
    try:
        return replay(finalize(drafts))
    except LedgerError as error:
        failed = re.match(r'#(\d+):', str(error))
        if not failed:
            raise MigrationError('oracle menolak hasil migrasi') from error
        draft = drafts[int(failed.group(1)) - 1]
        raise MigrationError(f'oracle menolak event #{failed.group(1)} '
                             f'({draft.rule}, baris lama {list(draft.rows)})') from error


def cash_gap_against_book(drafts, book):
    headroom = usd(sum((d.event.amount_usd + d.event.fee_usd for d in drafts), Decimal(1)))
    funding = Draft(cash_event('DEPOSIT', headroom, 'headroom', None), 'headroom', ())
    return usd(book_cash(book) - (replay_drafts([funding] + drafts).cash - headroom))


def reconcile(old_era, new_era, book, decision):
    cash_gap = cash_gap_against_book(old_era + new_era, book)
    if cash_gap == 0 or decision == 'reject':
        return old_era + new_era, cash_gap
    if not old_era + new_era:
        raise MigrationError('buku kosong tapi kas tidak nol')
    anchor = (old_era[-1] if old_era else new_era[0]).event.occurred_at
    event = cash_event('PROFIT' if cash_gap > 0 else 'LOSS', abs(cash_gap), RECONCILIATION_NOTE, anchor)
    return old_era + [Draft(event, 'reconciliation', ())] + new_era, cash_gap


def validate_corrections(corrections, rows):
    if not isinstance(corrections, (list, tuple)):
        raise MigrationError('koreksi harus berupa daftar')
    row_ids = {r.id for r in rows}
    for position, correction in enumerate(corrections, start=1):
        label = f'koreksi ke-{position}'
        if not isinstance(correction, dict) or not {'row', 'amount_usd'} <= correction.keys():
            raise MigrationError(f'{label}: wajib punya row dan amount_usd')
        row_id = correction['row']
        if isinstance(row_id, bool) or not isinstance(row_id, int) or row_id not in row_ids:
            raise MigrationError(f'{label}: row harus nomor baris lama yang ada')
        try:
            amount = to_decimal(correction['amount_usd'])
            valid_amount = amount.is_finite() and amount > 0 and amount == round(amount, USD_PLACES)
        except InvalidOperation:
            valid_amount = False
        if not valid_amount:
            raise MigrationError(f'{label}: amount_usd harus positif dengan paling banyak {USD_PLACES} desimal')


def apply_corrections(drafts, corrections):
    corrected = list(drafts)
    for correction in corrections:
        row_id = int(correction['row'])
        target = next((d for d in drafts if d.rule == 'loss' and d.rows == (row_id,)), None)
        if target is None:
            raise MigrationError(f'koreksi: baris lama #{row_id} bukan LOSS kas yang termigrasi')
        note = f'correction #{row_id}'
        moment = corrected[-1].event.occurred_at
        corrected.append(Draft(Event(0, 'REVERSAL', note=note, occurred_at=moment, source=SOURCE),
                               'correction', (), target))
        corrected.append(Draft(Event(0, 'LOSS', to_decimal(correction['amount_usd']), note=note,
                                     occurred_at=moment, source=SOURCE), 'correction', ()))
    return corrected


def compare(replayed, book_value, tolerance, expected_difference=ZERO):
    return {'replay': format(replayed, 'f'), 'book': format(book_value, 'f'),
            'match': abs(replayed + expected_difference - book_value) <= tolerance}


def build_report(rows, drafts, state, book, cash_gap, decision, correction_count, dust_adjusted,
                 manual_pairing_count=0):
    left_out = cash_gap if decision == 'reject' else ZERO
    manual_fees = sum((d.event.fee_usd for d in drafts if d.rule.startswith('manual-paired')), ZERO)
    rules = {}
    for draft in drafts:
        counts = rules.setdefault(draft.rule, {'events': 0, 'rows': 0})
        counts['events'] += 1
        counts['rows'] += len(draft.rows)

    book_positions = {symbol: holding for symbol, holding in book['holdings'].items()
                      if symbol != CASH_SYMBOL and abs(to_decimal(holding['amount'])) > DUST_QUANTITY}
    positions = {}
    for asset in sorted(set(book_positions) | set(state.positions)):
        holding = book_positions.get(asset, {})
        position = state.positions.get(asset, Position())
        positions[asset] = {
            'quantity': compare(position.qty, to_decimal(holding.get('amount', 0)), DUST_QUANTITY),
            'cost': compare(position.cost, to_decimal(holding.get('total_cost', 0)), MATCH_TOLERANCE_USD),
        }
    totals = {
        'cash': {**compare(state.cash, book_cash(book), MATCH_TOLERANCE_USD, left_out),
                 'expected_difference': format(left_out, 'f')},
        'realized_pnl_excluding_reconciliation': compare(
            state.realized_pnl - (cash_gap - left_out) + manual_fees,
            to_decimal(book.get('realized_pnl_total', 0)), MATCH_TOLERANCE_USD),
    }
    mismatches = ([name for name, check in totals.items() if not check['match']]
                  + [f'{asset}.{field}' for asset, checks in positions.items()
                     for field, check in checks.items() if not check['match']])
    baseline = book.get('capital_baseline')
    return {
        'rows_total': len(rows),
        'rules': rules,
        'dust_adjusted_sells': dust_adjusted,
        'reconciliation_cash_effect_usd': format(cash_gap, 'f'),
        'reconciliation_decision': decision,
        'corrections': correction_count,
        'manual_pairings': manual_pairing_count,
        'manual_pair_fees_usd': format(manual_fees, 'f'),
        'capital': {
            'replay': format(state.capital, 'f'),
            'capital_baseline': None if baseline is None else format(to_decimal(baseline['amount']), 'f'),
            'book_external_capital': format(to_decimal(book.get('external_capital', 0)), 'f'),
        },
        'comparison': {**totals, 'positions': positions},
        'mismatches': mismatches,
        'matches': not mismatches,
    }


def rfc3339_utc(moment):
    return moment.astimezone(timezone.utc).replace(tzinfo=None).isoformat() + 'Z'


def to_contract(drafts):
    return [{'event_type': e.type, 'asset': e.asset,
             'quantity': _fixed(e.quantity, QTY_PLACES),
             'price_usd': _fixed(e.price_usd, USD_PLACES),
             'amount_usd': _fixed(e.amount_usd, USD_PLACES),
             'fee_usd': _fixed(e.fee_usd, USD_PLACES),
             'note': e.note,
             'reverses_index': None if e.reverses_seq is None else e.reverses_seq - 1,
             'occurred_at': rfc3339_utc(e.occurred_at),
             'source': e.source}
            for e in finalize(drafts)]


def migrate(book, corrections=(), reconciliation: Literal['accept', 'reject'] | None = None,
            pairings=()):
    rows = parse_book(book)
    validate_corrections(corrections, rows)
    old_era, new_era = convert(rows, pairings)
    dust_adjusted = settle_dust_sells(old_era + new_era)
    drafts, cash_gap = reconcile(old_era, new_era, book, reconciliation)
    state_before_corrections = replay_drafts(drafts)
    final = apply_corrections(drafts, corrections)
    replay_drafts(final)
    report = build_report(rows, final, state_before_corrections, book, cash_gap,
                          reconciliation, len(corrections), dust_adjusted, len(pairings))
    return (None if reconciliation is None else to_contract(final)), report


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f, parse_float=Decimal)


def render_json(data):
    return (json.dumps(data, ensure_ascii=False, indent=1) + '\n').encode('utf-8')


def read_bytes(path):
    with open(path, 'rb') as f:
        return f.read()


def write_atomically(path, content):
    descriptor, temporary_path = tempfile.mkstemp(dir=os.path.dirname(path) or '.',
                                                  prefix=f'.{os.path.basename(path)}.', suffix='.tmp')
    try:
        with os.fdopen(descriptor, 'wb') as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m crypto_analyzer.migration.legacy')
    parser.add_argument('book')
    parser.add_argument('output_dir')
    parser.add_argument('--corrections')
    parser.add_argument('--reconciliation', choices=('accept', 'reject'))
    parser.add_argument('--pairings')
    args = parser.parse_args(argv)
    try:
        return run(args)
    except MigrationError as error:
        print(error, file=sys.stderr)
    except OSError as error:
        print(f'gagal membaca atau menulis berkas ({type(error).__name__})', file=sys.stderr)
    except (json.JSONDecodeError, KeyError, ValueError, InvalidOperation, RecursionError) as error:
        print(f'masukan tidak sah ({type(error).__name__})', file=sys.stderr)
    return 1


def run(args):
    corrections = read_json(args.corrections) if args.corrections else []
    pairings = read_json(args.pairings) if args.pairings else []
    if os.path.getsize(args.book) > MAX_BOOK_BYTES:
        raise MigrationError('berkas buku lebih dari 50 MB, tidak dibaca')
    events, report = migrate(read_json(args.book), corrections, args.reconciliation, pairings)

    outputs = ([] if events is None else [(EVENTS_FILE, events)]) + [(REPORT_FILE, report)]
    contents = {name: render_json(data) for name, data in outputs}
    paths = {name: os.path.join(args.output_dir, name) for name in (EVENTS_FILE, REPORT_FILE)}
    if any(os.path.islink(path) for path in paths.values()):
        raise MigrationError('berkas keluaran adalah symlink, tidak ditulis')
    existing = {name: read_bytes(path) for name, path in paths.items() if os.path.exists(path)}
    if any(contents.get(name) != content for name, content in existing.items()):
        raise MigrationError('folder output berisi hasil run lain yang berbeda; pilih folder output lain')
    os.makedirs(args.output_dir, exist_ok=True)
    for name, content in contents.items():
        if name not in existing:
            write_atomically(paths[name], content)
    for rule, counts in report['rules'].items():
        print(f"{rule:<20}{counts['rows']:>6} baris{counts['events']:>6} event")
    print('cocok dengan buku lama' if report['matches']
          else 'TIDAK cocok: ' + ', '.join(report['mismatches']))
    if events is None:
        print(f'{EVENTS_FILE} belum ditulis: periksa {REPORT_FILE}, lalu jalankan ulang dengan '
              '--reconciliation accept atau --reconciliation reject')
    return 0


if __name__ == '__main__':
    sys.exit(main())
