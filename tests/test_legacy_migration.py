import copy
import io
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from decimal import Decimal as D

from crypto_analyzer.migration import legacy
from crypto_analyzer.migration.legacy import RECONCILIATION_NOTE, MigrationError, migrate
from crypto_analyzer.oracle.ledger import Event, replay
from crypto_analyzer.portofolio.tracker import PortofolioTracker

OLD = '2026-08-11T10:11:00'
OLD_PLUS_ONE_DAY = '2026-08-12T10:11:00'
OLD_PLUS_ONE_DAY_ONE_MINUTE = '2026-08-12T10:12:00'
NEW = '2026-10-05T09:00:00'
CONTRACT_KEYS = {'event_type', 'asset', 'quantity', 'price_usd', 'amount_usd', 'fee_usd',
                 'note', 'reverses_index', 'occurred_at', 'source'}
RFC3339_UTC = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$')
PLAIN_DECIMAL = re.compile(r'^\d+(\.\d+)?$')


def row(symbol, type, amount, price, timestamp=OLD, settle=None, note=None):
    r = {'timestamp': timestamp, 'symbol': symbol, 'type': type,
         'amount': amount, 'price': price, 'total': amount * price}
    if settle is not None:
        r['settle_in_usdt'] = settle
    if note is not None:
        r['note'] = note
    return r


def loss(amount, note='rugi uji'):
    return row('USDT', 'LOSS', amount, 0, NEW, settle=False, note=note)


def legacy_book(rows, baseline=None):
    with tempfile.TemporaryDirectory() as folder:
        tracker = PortofolioTracker(os.path.join(folder, 'portofolio.json'))
    if baseline is not None:
        tracker.portofolio['capital_baseline'] = {'amount': baseline, 'note': 'uji', 'set_at': OLD}
    transactions = copy.deepcopy(rows)
    rebuilt = tracker._replay(transactions)
    book = {'holdings': rebuilt['holdings'], 'transactions': transactions,
            'realized_pnl_total': rebuilt['realized_pnl_total'],
            'external_capital': rebuilt['external_capital']}
    if baseline is not None:
        book['capital_baseline'] = tracker.portofolio['capital_baseline']
    return book


def to_oracle(events):
    def dec(v):
        return None if v is None else D(v)
    return [Event(i, e['event_type'], D(e['amount_usd']), e['asset'], dec(e['quantity']),
                  dec(e['price_usd']), D(e['fee_usd']), e['note'],
                  None if e['reverses_index'] is None else e['reverses_index'] + 1,
                  occurred_at=datetime.fromisoformat(e['occurred_at']), source=e['source'])
            for i, e in enumerate(events, start=1)]


def accepted_migration(book, corrections=()):
    return migrate(book, corrections, reconciliation='accept')


def types(events):
    return [e['event_type'] for e in events]


def notes(events):
    return [e['note'] for e in events]


def surplus_rows():
    return [
        row('USDT', 'BUY', 1000.0, 1.0),
        row('AAA', 'BUY', 10.0, 10.0),
        row('USDT', 'SELL', 99.5, 1.0),
    ]


def read_json_or_none(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def run_cli(book, *flags, corrections=None, pairings=None):
    with tempfile.TemporaryDirectory() as folder:
        book_path = os.path.join(folder, 'portofolio.json')
        out_dir = os.path.join(folder, 'out')
        with open(book_path, 'w', encoding='utf-8') as f:
            json.dump(book, f)
        argv = [book_path, out_dir, *flags]
        for name, content in (('corrections', corrections), ('pairings', pairings)):
            if content is not None:
                path = os.path.join(folder, f'{name}.json')
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump(content, f)
                argv += [f'--{name}', path]
        printed = io.StringIO()
        with redirect_stdout(printed), redirect_stderr(printed):
            code = legacy.main(argv)
        events = read_json_or_none(os.path.join(out_dir, 'legacy-events.json'))
        report = read_json_or_none(os.path.join(out_dir, 'migration-report.json'))
    return code, printed.getvalue(), events, report


def mixed_rows():
    return [
        row('USDT', 'BUY', 1000.0, 1.0),
        row('AAA', 'BUY', 10.0, 10.0),
        row('USDT', 'SELL', 100.0, 1.0),
        row('BBB', 'BUY', 5.0, 20.0),
        row('AAA', 'SELL', 4.0, 15.0),
        row('USDT', 'BUY', 60.0, 1.0),
        row('USDT', 'SELL', 50.0, 1.0, OLD_PLUS_ONE_DAY_ONE_MINUTE),
        row('USDT', 'DEPOSIT', 200.0, 1.0, NEW, settle=False),
        row('AAA', 'BUY', 2.0, 20.0, NEW, settle=True),
    ]


class TestOldEraPairing(unittest.TestCase):
    def test_buy_paired_with_sell_usdt_at_one_day_and_one_percent(self):
        events, _ = accepted_migration(legacy_book([
            row('USDT', 'BUY', 1000.0, 1.0),
            row('AAA', 'BUY', 10.0, 10.0),
            row('USDT', 'SELL', 101.0, 1.0, OLD_PLUS_ONE_DAY),
        ]))
        self.assertEqual(types(events)[:2], ['DEPOSIT', 'BUY'])
        buy = events[1]
        self.assertEqual((buy['asset'], D(buy['quantity']), D(buy['price_usd'])),
                         ('AAA', D('10'), D('10')))
        self.assertTrue(buy['note'].startswith('old-paired-buy'))

    def test_no_pair_beyond_one_day(self):
        events, _ = accepted_migration(legacy_book([
            row('USDT', 'BUY', 1000.0, 1.0),
            row('AAA', 'BUY', 10.0, 10.0),
            row('USDT', 'SELL', 100.0, 1.0, OLD_PLUS_ONE_DAY_ONE_MINUTE),
        ]))
        self.assertEqual(types(events), ['DEPOSIT', 'FIAT_BUY', 'WITHDRAW'])

    def test_no_pair_beyond_one_percent(self):
        events, _ = accepted_migration(legacy_book([
            row('USDT', 'BUY', 1000.0, 1.0),
            row('AAA', 'BUY', 10.0, 10.0),
            row('USDT', 'SELL', 101.01, 1.0),
        ]))
        self.assertEqual(types(events), ['DEPOSIT', 'FIAT_BUY', 'WITHDRAW'])

    def test_sell_paired_with_buy_usdt(self):
        events, _ = accepted_migration(legacy_book([
            row('USDT', 'BUY', 1000.0, 1.0),
            row('AAA', 'BUY', 10.0, 10.0),
            row('USDT', 'SELL', 100.0, 1.0),
            row('AAA', 'SELL', 10.0, 12.0),
            row('USDT', 'BUY', 120.0, 1.0),
        ]))
        self.assertEqual(types(events), ['DEPOSIT', 'BUY', 'SELL'])
        self.assertTrue(events[2]['note'].startswith('old-paired-sell'))

    def test_unpaired_coin_trades_become_fiat_buy_and_fiat_sell(self):
        events, _ = accepted_migration(legacy_book([
            row('BBB', 'BUY', 5.0, 20.0),
            row('BBB', 'SELL', 2.0, 25.0),
        ]))
        self.assertEqual(types(events), ['FIAT_BUY', 'FIAT_SELL'])
        self.assertTrue(events[0]['note'].startswith('old-unpaired-buy'))
        self.assertTrue(events[1]['note'].startswith('old-unpaired-sell'))

    def test_leftover_usdt_rows_become_deposit_and_withdraw(self):
        events, _ = accepted_migration(legacy_book([
            row('USDT', 'BUY', 500.0, 1.0),
            row('USDT', 'SELL', 200.0, 1.0, OLD_PLUS_ONE_DAY_ONE_MINUTE),
        ]))
        self.assertEqual(types(events), ['DEPOSIT', 'WITHDRAW'])
        self.assertEqual([D(e['amount_usd']) for e in events], [D('500'), D('200')])
        self.assertTrue(events[0]['note'].startswith('old-usdt-deposit'))
        self.assertTrue(events[1]['note'].startswith('old-usdt-withdraw'))

    def test_inflows_before_outflows_within_same_timestamp(self):
        book = {'transactions': [row('USDT', 'SELL', 300.0, 1.0), row('USDT', 'BUY', 500.0, 1.0)],
                'holdings': {'USDT': {'amount': 200.0, 'total_cost': 200.0,
                                      'avg_entry': 1.0, 'realized_pnl': 0}},
                'realized_pnl_total': 0, 'external_capital': 0}
        events, _ = accepted_migration(book)
        self.assertEqual(types(events), ['DEPOSIT', 'WITHDRAW'])
        self.assertEqual(replay(to_oracle(events)).cash, D('200'))

    def test_era_is_read_from_the_row_not_the_date(self):
        events, _ = accepted_migration(legacy_book([
            row('USDT', 'BUY', 1000.0, 1.0, NEW),
            row('AAA', 'BUY', 10.0, 10.0, NEW),
            row('USDT', 'SELL', 100.0, 1.0, NEW),
        ]))
        self.assertEqual(types(events), ['DEPOSIT', 'BUY'])


OLD_PLUS_THREE_DAYS = '2026-08-14T10:11:00'


def pairing(coin_row, cash_row, difference):
    return {'coin_row': coin_row, 'cash_row': cash_row, 'difference': difference}


def manual_sell_rows(usdt_received):
    return [
        row('USDT', 'BUY', 1000.0, 1.0),
        row('AAA', 'BUY', 10.0, 10.0),
        row('USDT', 'SELL', 100.0, 1.0),
        row('AAA', 'SELL', 4.0, 15.0, OLD_PLUS_ONE_DAY),
        row('USDT', 'BUY', usdt_received, 1.0, OLD_PLUS_ONE_DAY),
    ]


def late_cash_rows(usdt_paid):
    return [
        row('USDT', 'BUY', 1000.0, 1.0),
        row('AAA', 'BUY', 10.0, 10.0),
        row('USDT', 'SELL', usdt_paid, 1.0, OLD_PLUS_THREE_DAYS),
    ]


class TestManualPairing(unittest.TestCase):
    def test_pair_beyond_time_limit_is_one_buy_dated_at_the_coin_row(self):
        events, report = migrate(legacy_book(late_cash_rows(100.0)), reconciliation='accept',
                                 pairings=[pairing(1, 2, 'coin_value')])
        self.assertEqual(types(events), ['DEPOSIT', 'BUY'])
        buy = events[1]
        self.assertEqual(buy['occurred_at'], '2026-08-11T03:11:00Z')
        self.assertEqual(buy['note'], 'manual-paired-buy #1+2')
        self.assertEqual((D(buy['amount_usd']), D(buy['fee_usd'])), (D('100'), D('0')))
        self.assertEqual(report['manual_pairings'], 1)
        self.assertEqual(report['rules']['manual-paired-buy'], {'events': 1, 'rows': 2})
        self.assertNotIn('old-usdt-withdraw', report['rules'])
        self.assertTrue(report['matches'], report['mismatches'])

    def test_fee_mode_sell_moves_exactly_the_usdt_value(self):
        book = legacy_book(manual_sell_rows(58.0))
        events, report = migrate(book, reconciliation='accept', pairings=[pairing(3, 4, 'fee')])
        self.assertEqual(types(events), ['DEPOSIT', 'BUY', 'SELL'])
        sell = events[2]
        self.assertEqual(sell['note'], 'manual-paired-sell #3+4')
        self.assertEqual((D(sell['amount_usd']), D(sell['fee_usd'])), (D('60'), D('2')))
        state = replay(to_oracle(events))
        self.assertEqual(state.cash, D('958'))
        self.assertEqual(state.cash, D(str(book['holdings']['USDT']['amount'])))
        self.assertEqual((state.positions['AAA'].qty, state.positions['AAA'].cost), (D('6'), D('60')))
        self.assertEqual(report['rules']['manual-paired-sell'], {'events': 1, 'rows': 2})
        self.assertEqual(D(report['manual_pair_fees_usd']), D('2'))
        self.assertEqual(D(report['reconciliation_cash_effect_usd']), D('0'))
        self.assertNotIn(RECONCILIATION_NOTE, notes(events))
        self.assertEqual(report['mismatches'], [])

    def test_fee_mode_buy_charges_the_extra_usdt_paid(self):
        events, report = migrate(legacy_book(late_cash_rows(103.0)), reconciliation='accept',
                                 pairings=[pairing(1, 2, 'fee')])
        self.assertEqual(types(events), ['DEPOSIT', 'BUY'])
        self.assertEqual((D(events[1]['amount_usd']), D(events[1]['fee_usd'])), (D('100'), D('3')))
        self.assertEqual(replay(to_oracle(events)).cash, D('897'))
        self.assertEqual(D(report['manual_pair_fees_usd']), D('3'))
        self.assertEqual(report['mismatches'], [])

    def test_coin_value_mode_sends_the_gap_to_reconciliation(self):
        events, report = migrate(legacy_book(late_cash_rows(103.0)), reconciliation='accept',
                                 pairings=[pairing(1, 2, 'coin_value')])
        self.assertEqual(types(events), ['DEPOSIT', 'BUY', 'LOSS'])
        self.assertEqual((D(events[1]['amount_usd']), D(events[1]['fee_usd'])), (D('100'), D('0')))
        self.assertEqual(events[2]['note'], RECONCILIATION_NOTE)
        self.assertEqual(D(report['reconciliation_cash_effect_usd']), D('-3'))
        self.assertEqual(D(report['manual_pair_fees_usd']), D('0'))
        self.assertEqual(report['mismatches'], [])

    def test_fee_cannot_be_negative(self):
        cases = {
            'sell received more than coin value': (manual_sell_rows(62.0), pairing(3, 4, 'fee'), r'#3\+#4'),
            'buy paid less than coin value': (late_cash_rows(97.0), pairing(1, 2, 'fee'), r'#1\+#2'),
        }
        for name, (rows, manual, ids) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(MigrationError, ids) as raised:
                migrate(legacy_book(rows), pairings=[manual])
            self.assertNotIn('62', str(raised.exception))
            self.assertNotIn('97', str(raised.exception))

    def test_invalid_pairings_name_the_rows(self):
        book = legacy_book(late_cash_rows(100.0) + [
            row('USDT', 'BUY', 50.0, 1.0, OLD_PLUS_THREE_DAYS),
            row('AAA', 'BUY', 1.0, 10.0, NEW, settle=True),
            row('BBB', 'BUY', 2.0, 25.0),
        ])
        cases = {
            'missing row': ([pairing(99, 2, 'fee')], r'#99\+#2'),
            'same direction': ([pairing(1, 3, 'fee')], r'#1\+#3'),
            'coin row is cash': ([pairing(3, 2, 'fee')], r'#3\+#2'),
            'new era row': ([pairing(4, 2, 'coin_value')], r'#4\+#2'),
            'row reused': ([pairing(1, 2, 'coin_value'), pairing(5, 2, 'coin_value')], r'#5\+#2'),
            'unknown mode': ([pairing(1, 2, 'split')], r'#1\+#2'),
        }
        for name, (pairings, ids) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(MigrationError, ids):
                migrate(book, pairings=pairings)


class TestNewEra(unittest.TestCase):
    def test_rows_pass_through_in_order(self):
        events, report = accepted_migration(legacy_book([
            row('USDT', 'DEPOSIT', 1000.0, 1.0, NEW, settle=False),
            row('AAA', 'BUY', 10.0, 20.0, NEW, settle=True),
            row('AAA', 'SELL', 4.0, 25.0, NEW, settle=True),
            row('BBB', 'BUY', 2.0, 30.0, NEW, settle=False),
            row('BBB', 'SELL', 1.0, 35.0, NEW, settle=False),
            loss(5.0),
        ]))
        self.assertEqual(types(events), ['DEPOSIT', 'BUY', 'SELL', 'FIAT_BUY', 'FIAT_SELL', 'LOSS'])
        self.assertEqual([e['note'].split()[0] for e in events],
                         ['deposit', 'new-buy', 'new-sell', 'new-fiat-buy', 'new-fiat-sell', 'loss'])
        self.assertNotIn(RECONCILIATION_NOTE, [e['note'] for e in events])
        self.assertTrue(report['matches'], report['mismatches'])

    def test_dust_oversell_closes_the_position(self):
        events, report = accepted_migration(legacy_book([
            row('USDT', 'DEPOSIT', 100.0, 1.0, NEW, settle=False),
            row('AAA', 'BUY', 0.0362518, 100.0, NEW, settle=True),
            row('AAA', 'SELL', 0.03625181, 100.0, NEW, settle=True),
        ]))
        self.assertEqual(replay(to_oracle(events)).positions, {})
        self.assertEqual(report['dust_adjusted_sells'], 1)
        self.assertTrue(report['matches'], report['mismatches'])


class TestReconciliation(unittest.TestCase):
    def test_cash_difference_becomes_one_explicit_event_at_end_of_old_era(self):
        book = legacy_book([
            row('USDT', 'BUY', 1000.0, 1.0),
            row('AAA', 'BUY', 10.0, 9.95),
            row('USDT', 'SELL', 100.0, 1.0),
            row('USDT', 'DEPOSIT', 50.0, 1.0, NEW, settle=False),
        ])
        events, report = accepted_migration(book)
        self.assertEqual(types(events), ['DEPOSIT', 'BUY', 'LOSS', 'DEPOSIT'])
        reconciliation = events[2]
        self.assertEqual(reconciliation['note'], RECONCILIATION_NOTE)
        self.assertEqual(D(reconciliation['amount_usd']), D('0.5'))
        self.assertEqual(reconciliation['source'], 'legacy')
        self.assertEqual(replay(to_oracle(events)).cash, D('950'))
        self.assertEqual(report['rules']['reconciliation'], {'events': 1, 'rows': 0})
        self.assertTrue(report['matches'], report['mismatches'])

    def test_surplus_in_old_book_becomes_profit(self):
        events, _ = accepted_migration(legacy_book([
            row('USDT', 'BUY', 1000.0, 1.0),
            row('AAA', 'BUY', 10.0, 10.0),
            row('USDT', 'SELL', 99.5, 1.0),
        ]))
        self.assertEqual(types(events), ['DEPOSIT', 'BUY', 'PROFIT'])
        self.assertEqual(events[2]['note'], RECONCILIATION_NOTE)

    def test_without_decision_there_are_no_events_but_the_report_shows_the_difference(self):
        events, report = migrate(legacy_book(surplus_rows()))
        self.assertIsNone(events)
        self.assertIsNone(report['reconciliation_decision'])
        self.assertEqual(D(report['reconciliation_cash_effect_usd']), D('0.5'))

    def test_reject_leaves_the_difference_out_and_reports_it_as_expected(self):
        events, report = migrate(legacy_book(surplus_rows()), reconciliation='reject')
        self.assertEqual(types(events), ['DEPOSIT', 'BUY'])
        self.assertNotIn(RECONCILIATION_NOTE, notes(events))
        self.assertEqual(replay(to_oracle(events)).cash, D('900'))
        self.assertEqual(report['reconciliation_decision'], 'reject')
        self.assertEqual(D(report['reconciliation_cash_effect_usd']), D('0.5'))
        self.assertEqual(D(report['comparison']['cash']['expected_difference']), D('0.5'))
        self.assertNotIn('reconciliation', report['rules'])
        self.assertEqual(report['mismatches'], [])

    def test_accept_covers_new_era_spending_of_the_reconciled_cash(self):
        book = legacy_book(surplus_rows() + [row('AAA', 'BUY', 1.0, 900.25, NEW, settle=True)])
        events, report = accepted_migration(book)
        self.assertEqual(types(events), ['DEPOSIT', 'BUY', 'PROFIT', 'BUY'])
        self.assertEqual(replay(to_oracle(events)).cash, D('0.25'))
        self.assertTrue(report['matches'], report['mismatches'])

    def test_without_difference_both_decisions_give_the_same_events(self):
        book = legacy_book(mixed_rows())
        accepted, _ = accepted_migration(book)
        rejected, _ = migrate(book, reconciliation='reject')
        self.assertEqual(accepted, rejected)
        self.assertNotIn(RECONCILIATION_NOTE, notes(accepted))


class TestCorrections(unittest.TestCase):
    def setUp(self):
        self.book = legacy_book([
            row('USDT', 'DEPOSIT', 100.0, 1.0, NEW, settle=False),
            loss(30.0, 'kelebihan catat uji'),
        ])

    def test_correction_appends_reversal_and_correct_loss(self):
        events, report = accepted_migration(self.book, [{'row': 1, 'amount_usd': '3'}])
        self.assertEqual(types(events), ['DEPOSIT', 'LOSS', 'REVERSAL', 'LOSS'])
        self.assertEqual(events[2]['reverses_index'], 1)
        self.assertEqual(D(events[3]['amount_usd']), D('3'))
        self.assertTrue(all(e['note'].startswith('correction #1') for e in events[2:]))
        self.assertEqual(replay(to_oracle(events)).cash, D('97'))
        self.assertEqual(report['corrections'], 1)
        self.assertTrue(report['matches'], report['mismatches'])

    def test_correction_must_target_a_loss_row(self):
        with self.assertRaises(MigrationError):
            migrate(self.book, [{'row': 0, 'amount_usd': '3'}])


class TestOutputFormat(unittest.TestCase):
    def test_contract_fields_are_strings_and_rfc3339_utc(self):
        events, _ = accepted_migration(legacy_book(mixed_rows()))
        json.dumps(events)
        for e in events:
            with self.subTest(event=e):
                self.assertEqual(set(e), CONTRACT_KEYS)
                self.assertEqual(e['source'], 'legacy')
                self.assertRegex(e['occurred_at'], RFC3339_UTC)
                self.assertIsNone(e['reverses_index'])
                for key in ('amount_usd', 'fee_usd', 'quantity', 'price_usd'):
                    if e[key] is not None:
                        self.assertIsInstance(e[key], str)
                        self.assertRegex(e[key], PLAIN_DECIMAL)
        self.assertEqual(events[0]['occurred_at'], '2026-08-11T03:11:00Z')

    def test_tiny_values_have_no_exponent(self):
        events, _ = accepted_migration(legacy_book([
            row('USDT', 'DEPOSIT', 1.0, 1.0, NEW, settle=False),
            row('AAA', 'BUY', 1e-7, 50000.0, NEW, settle=False),
            row('BBB', 'BUY', 1000000.0, 2.5e-5, NEW, settle=False),
        ]))
        self.assertEqual(D(events[1]['quantity']), D('0.0000001'))
        self.assertEqual(D(events[2]['price_usd']), D('0.000025'))
        self.assertNotIn('E', events[1]['quantity'] + events[2]['price_usd'])

    def test_output_replays_in_oracle(self):
        events, _ = accepted_migration(legacy_book(mixed_rows() + [loss(10.0)]), [{'row': 9, 'amount_usd': '4'}])
        state = replay(to_oracle(events))
        self.assertEqual(state.cost_basis, state.capital + state.realized_pnl)


class TestReport(unittest.TestCase):
    def test_counts_rows_per_rule_and_compares_with_book(self):
        _, report = migrate(legacy_book(mixed_rows(), baseline=500.0))
        self.assertEqual(report['rows_total'], 9)
        self.assertEqual(report['rules'], {
            'old-usdt-deposit': {'events': 1, 'rows': 1},
            'old-paired-buy': {'events': 1, 'rows': 2},
            'old-unpaired-buy': {'events': 1, 'rows': 1},
            'old-paired-sell': {'events': 1, 'rows': 2},
            'old-usdt-withdraw': {'events': 1, 'rows': 1},
            'deposit': {'events': 1, 'rows': 1},
            'new-buy': {'events': 1, 'rows': 1},
        })
        self.assertEqual(D(report['capital']['replay']), D('1250'))
        self.assertEqual(D(report['capital']['capital_baseline']), D('500'))
        self.assertEqual(set(report['comparison']['positions']), {'AAA', 'BBB'})
        self.assertTrue(report['matches'], report['mismatches'])
        self.assertEqual(report['mismatches'], [])
        json.dumps(report)

    def test_mismatch_is_listed(self):
        book = legacy_book(mixed_rows())
        book['holdings']['AAA']['total_cost'] += 1
        _, report = migrate(book)
        self.assertFalse(report['matches'])
        self.assertEqual(report['mismatches'], ['AAA.cost'])


class TestCli(unittest.TestCase):
    def test_writes_both_files_and_prints_no_amounts(self):
        book = legacy_book([row('USDT', 'BUY', 1234.5, 1.0), loss(56.75)])
        code, printed, events, report = run_cli(book, '--reconciliation', 'accept',
                                                corrections=[{'row': 1, 'amount_usd': '7.25'}])
        self.assertEqual(code, 0)
        self.assertEqual(types(events), ['DEPOSIT', 'LOSS', 'REVERSAL', 'LOSS'])
        self.assertTrue(report['matches'])
        self.assertIn('old-usdt-deposit', printed)
        for amount in ('1234', '56.75', '7.25', '1177'):
            self.assertNotIn(amount, printed)

    def test_without_decision_writes_only_the_report(self):
        code, printed, events, report = run_cli(legacy_book(surplus_rows()))
        self.assertEqual(code, 0)
        self.assertIsNone(events)
        self.assertIsNone(report['reconciliation_decision'])
        self.assertIn('old-paired-buy', printed)
        self.assertIn('--reconciliation accept', printed)
        self.assertIn('--reconciliation reject', printed)
        for amount in ('1000', '99.5', '0.5', '900'):
            self.assertNotIn(amount, printed)

    def test_accept_writes_the_reconciliation_event(self):
        code, _, events, report = run_cli(legacy_book(surplus_rows()), '--reconciliation', 'accept')
        self.assertEqual(code, 0)
        self.assertIn(RECONCILIATION_NOTE, notes(events))
        self.assertEqual(report['reconciliation_decision'], 'accept')
        self.assertTrue(report['matches'], report['mismatches'])

    def test_reject_writes_events_without_it_that_still_replay(self):
        code, _, events, report = run_cli(legacy_book(surplus_rows()), '--reconciliation', 'reject')
        self.assertEqual(code, 0)
        self.assertNotIn(RECONCILIATION_NOTE, notes(events))
        replay(to_oracle(events))
        self.assertEqual(report['reconciliation_decision'], 'reject')
        self.assertNotIn('cash', report['mismatches'])
        self.assertTrue(report['matches'], report['mismatches'])

    def test_reject_fails_when_new_era_needs_the_reconciled_cash(self):
        book = legacy_book(surplus_rows() + [row('AAA', 'BUY', 1.0, 900.25, NEW, settle=True)])
        code, printed, events, _ = run_cli(book, '--reconciliation', 'reject')
        self.assertNotEqual(code, 0)
        self.assertIsNone(events)
        self.assertIn('new-buy', printed)
        self.assertIn('[3]', printed)
        for amount in ('1000', '99.5', '0.5', '900', '0.25'):
            self.assertNotIn(amount, printed)

    def test_pairings_file_is_applied_and_prints_no_amounts(self):
        code, printed, events, report = run_cli(legacy_book(manual_sell_rows(58.0)),
                                                '--reconciliation', 'accept',
                                                pairings=[pairing(3, 4, 'fee')])
        self.assertEqual(code, 0)
        self.assertEqual(types(events), ['DEPOSIT', 'BUY', 'SELL'])
        self.assertEqual(report['manual_pairings'], 1)
        self.assertTrue(report['matches'], report['mismatches'])
        self.assertIn('manual-paired-sell', printed)
        for amount in ('1000', '958', '58', '60'):
            self.assertNotIn(amount, printed)

    def test_invalid_pairings_file_fails_without_amounts(self):
        code, printed, events, _ = run_cli(legacy_book(manual_sell_rows(62.0)),
                                           '--reconciliation', 'accept',
                                           pairings=[pairing(3, 4, 'fee')])
        self.assertNotEqual(code, 0)
        self.assertIsNone(events)
        self.assertIn('#3+#4', printed)
        for amount in ('62', '60', '1000'):
            self.assertNotIn(amount, printed)


if __name__ == '__main__':
    unittest.main()
