import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D

from crypto_analyzer.migration import legacy
from crypto_analyzer.migration.legacy import (LegacyRow, MigrationError, manual_paired_draft, manual_pairs,
                                              migrate, pair_rows, parse_book, parse_timestamp, read_json,
                                              rfc3339_utc, settle_dust_sells, single_row_draft)
from tests.test_legacy_migration import NEW, OLD, OLD_PLUS_ONE_DAY, OLD_PLUS_ONE_DAY_ONE_MINUTE, legacy_book, pairing, row

OLD_PLUS_THREE_DAYS = '2026-08-14T10:11:00'


def broad_rows():
    return [
        row('USDT', 'BUY', 2000.0, 1.0),
        row('AAA', 'BUY', 15.0, 12.0),
        row('USDT', 'SELL', 180.9, 1.0),
        row('BBB', 'BUY', 4.0, 35.0),
        row('AAA', 'SELL', 5.0, 14.0, OLD_PLUS_ONE_DAY),
        row('USDT', 'BUY', 70.0, 1.0, OLD_PLUS_ONE_DAY),
        row('USDT', 'SELL', 300.0, 1.0, OLD_PLUS_ONE_DAY_ONE_MINUTE),
        row('USDT', 'DEPOSIT', 400.0, 1.0, NEW, settle=False),
        row('AAA', 'BUY', 3.0, 16.0, NEW, settle=True),
        row('BBB', 'SELL', 1.0, 40.0, NEW, settle=False),
        row('CCC', 'PROFIT', 2.0, 3.5, NEW, note='hadiah uji'),
        row('USDT', 'LOSS', 7.5, 0, NEW, settle=False, note='rugi uji'),
        row('USDT', 'WITHDRAW', 25.0, 1.0, NEW, settle=False),
    ]


def shortfall_rows():
    return [
        row('USDT', 'BUY', 500.0, 1.0),
        row('AAA', 'BUY', 10.0, 9.95),
        row('USDT', 'SELL', 100.0, 1.0),
        row('USDT', 'DEPOSIT', 80.0, 1.0, NEW, settle=False),
        row('USDT', 'LOSS', 9.0, 0, NEW, settle=False, note='rugi uji'),
    ]


def late_pair_rows():
    return [
        row('USDT', 'BUY', 900.0, 1.0),
        row('AAA', 'BUY', 7.0, 20.0),
        row('USDT', 'SELL', 143.5, 1.0, OLD_PLUS_THREE_DAYS),
        row('AAA', 'SELL', 3.0, 25.0, OLD_PLUS_THREE_DAYS),
        row('USDT', 'BUY', 73.25, 1.0, OLD_PLUS_THREE_DAYS),
    ]


def dust_rows():
    return [
        row('USDT', 'DEPOSIT', 300.0, 1.0, NEW, settle=False),
        row('AAA', 'BUY', 0.0362518, 100.0, NEW, settle=True),
        row('AAA', 'SELL', 0.03625181, 100.0, NEW, settle=True),
        row('BBB', 'BUY', 2.5, 40.0, NEW, settle=True),
        row('BBB', 'SELL', 2.499999995, 41.0, NEW, settle=True),
    ]


SCENARIOS = {
    'broad without decision': (broad_rows, {}),
    'broad accept': (broad_rows, {'reconciliation': 'accept'}),
    'broad reject': (broad_rows, {'reconciliation': 'reject'}),
    'broad accept with correction': (broad_rows, {'reconciliation': 'accept',
                                                  'corrections': [{'row': 11, 'amount_usd': '2.5'}]}),
    'shortfall accept': (shortfall_rows, {'reconciliation': 'accept'}),
    'shortfall reject': (shortfall_rows, {'reconciliation': 'reject'}),
    'shortfall accept with correction': (shortfall_rows, {'reconciliation': 'accept',
                                                          'corrections': [{'row': 4, 'amount_usd': '1.25'}]}),
    'late pairs fee': (late_pair_rows, {'reconciliation': 'accept',
                                        'pairings': [pairing(1, 2, 'fee'), pairing(3, 4, 'fee')]}),
    'late pairs coin value': (late_pair_rows, {'reconciliation': 'accept',
                                               'pairings': [pairing(1, 2, 'coin_value'),
                                                            pairing(3, 4, 'coin_value')]}),
    'late pairs mixed modes rejected gap': (late_pair_rows, {'reconciliation': 'reject',
                                                             'pairings': [pairing(1, 2, 'fee'),
                                                                          pairing(3, 4, 'coin_value')]}),
    'dust accept': (dust_rows, {'reconciliation': 'accept'}),
}

EXPECTED_DIGESTS = {
    'broad without decision': '43461c8bd1e53163fc09c8aac1dc23ad15455835ee57b5a26c9076f3d5e45da4',
    'broad accept': 'b392c5be40ba95308f12f7a598bfdf8ce836f7e9cf8b463801b9fdfb47999152',
    'broad reject': 'f7bfa680ff644cea88b0f02ab3b6c6245df05e3b61c514fe5c68d179a6566d26',
    'broad accept with correction': '2753278d4290551316110b2f63d6ec25dd000f68ff2b9d467962602dccf17b27',
    'shortfall accept': '916e0273e83d1ef35f8716956f7b1ea4597436e79b81224e3d58649f33a0132c',
    'shortfall reject': '8e2952ced07389ed113824bbd9b03fcead0d90f0913535598d5e581d9dff7ee9',
    'shortfall accept with correction': '965f7cd6e3e0d44ddc1dbd3b771a25b4d226d3c7b237f66ae6e443e0f0f68084',
    'late pairs fee': 'f8bf8f966c80861ef2ece655657cc9a9fb6a2b3e53cac66efc9a8f6359d8f636',
    'late pairs coin value': 'e5d2132da8aea1d262524836705d529c6b130e3f632daa3f621452f0a0e60da3',
    'late pairs mixed modes rejected gap': 'be8ec71ddf75530a670d3f1bf173425e0e7360be73a31d0f830aa4ffa7ed3469',
    'dust accept': '774b66fc2c5e62519cbf458b2a3e18a54f67d1329f55f32ee7bf94b805f259d7',
}


def digest(rows_factory, options):
    events, report = migrate(legacy_book(rows_factory()), **options)
    canonical = json.dumps([events, report], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


class TestMigrationOutputIsUnchanged(unittest.TestCase):
    def test_valid_books_produce_the_pinned_events_and_report(self):
        for name, (rows_factory, options) in SCENARIOS.items():
            with self.subTest(name):
                self.assertEqual(digest(rows_factory, options), EXPECTED_DIGESTS[name])


EXPECTED_CLI_FILES = {
    'accept': {
        'legacy-events.json': '91dc0789972e132a1d67ca753c1fef66ba0868304809d968ca0bafa1502e79de',
        'migration-report.json': '617f5cfacfc395b29be5b7873f22cb0ee2176304937e909fb0fe1ccc9becfbb3',
    },
    'no decision': {
        'migration-report.json': 'f2bce8eca27c405c78450cfa56a9f2edbb6710a6eb52e5f228be3b479e0bcf71',
    },
}
RULE_LINES = (
    'old-usdt-deposit         1 baris     1 event\n'
    'old-paired-buy           2 baris     1 event\n'
    'old-unpaired-buy         1 baris     1 event\n'
    'old-paired-sell          2 baris     1 event\n'
    'old-usdt-withdraw        1 baris     1 event\n'
    'airdrop                  1 baris     1 event\n'
    'reconciliation           0 baris     1 event\n'
    'deposit                  1 baris     1 event\n'
    'new-buy                  1 baris     1 event\n'
    'new-fiat-sell            1 baris     1 event\n'
    'loss                     1 baris     1 event\n'
    'withdraw                 1 baris     1 event\n'
    'correction               0 baris     2 event\n'
    'cocok dengan buku lama\n'
)
EXPECTED_CLI_STDOUT = {
    'accept': RULE_LINES,
    'no decision': RULE_LINES + ('legacy-events.json belum ditulis: periksa migration-report.json, lalu jalankan '
                                 'ulang dengan --reconciliation accept atau --reconciliation reject\n'),
}


class TestCliOutputIsUnchanged(unittest.TestCase):
    def test_written_files_and_stdout_are_byte_identical(self):
        for name, flags in (('accept', ['--reconciliation', 'accept']), ('no decision', [])):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                book_path = os.path.join(folder, 'book.json')
                corrections_path = os.path.join(folder, 'corrections.json')
                out_dir = os.path.join(folder, 'out')
                with open(book_path, 'w', encoding='utf-8') as f:
                    json.dump(legacy_book(broad_rows()), f)
                with open(corrections_path, 'w', encoding='utf-8') as f:
                    json.dump([{'row': 11, 'amount_usd': '2.5'}], f)
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    code = legacy.main([book_path, out_dir, '--corrections', corrections_path, *flags])
                self.assertEqual(code, 0)
                self.assertEqual(stdout.getvalue(), EXPECTED_CLI_STDOUT[name])
                written = {}
                for file_name in sorted(os.listdir(out_dir)):
                    with open(os.path.join(out_dir, file_name), 'rb') as f:
                        written[file_name] = hashlib.sha256(f.read()).hexdigest()
                self.assertEqual(written, EXPECTED_CLI_FILES[name])


def legacy_row(row_id, symbol, type, amount, price='1', timestamp=OLD, settle=None, note=None):
    return LegacyRow(row_id, parse_timestamp(timestamp), symbol, type, D(amount), D(price), settle, note)


class TestPairRowsPins(unittest.TestCase):
    def test_greedy_first_coin_takes_the_shared_cash_row_even_when_a_later_coin_is_closer(self):
        rows = [legacy_row(0, 'AAA', 'BUY', '10.05', '10'), legacy_row(1, 'BBB', 'BUY', '10', '10'),
                legacy_row(2, 'USDT', 'SELL', '100')]
        self.assertEqual(pair_rows(rows), {0: rows[2]})

    def test_tied_cash_rows_go_to_the_lowest_row_id(self):
        rows = [legacy_row(0, 'AAA', 'BUY', '4', '25'), legacy_row(1, 'USDT', 'SELL', '100'),
                legacy_row(2, 'USDT', 'SELL', '100')]
        self.assertEqual(pair_rows(rows), {0: rows[1]})

    def test_zero_value_coin_pairs_only_with_a_zero_cash_row(self):
        coin = legacy_row(0, 'AAA', 'BUY', '3', '0')
        zero_cash = legacy_row(1, 'USDT', 'SELL', '0')
        self.assertEqual(pair_rows([coin, zero_cash]), {0: zero_cash})
        self.assertEqual(pair_rows([coin, legacy_row(1, 'USDT', 'SELL', '0.00000001')]), {})

    def test_boundaries_are_inclusive_and_one_tick_past_is_not_paired(self):
        cases = {
            'exactly one day': (OLD_PLUS_ONE_DAY, '200', True),
            'one microsecond past one day': ('2026-08-12T10:11:00.000001', '200', False),
            'exactly one percent above': (OLD, '202', True),
            'exactly one percent below': (OLD, '198', True),
            'one tick above one percent': (OLD, '202.00000001', False),
            'one tick below one percent': (OLD, '197.99999999', False),
        }
        for name, (timestamp, cash_amount, paired) in cases.items():
            with self.subTest(name):
                rows = [legacy_row(0, 'AAA', 'BUY', '8', '25'),
                        legacy_row(1, 'USDT', 'SELL', cash_amount, timestamp=timestamp)]
                self.assertEqual(pair_rows(rows), {0: rows[1]} if paired else {})

    def test_cash_row_in_the_same_direction_is_never_paired(self):
        for coin_type in ('BUY', 'SELL'):
            with self.subTest(coin_type):
                rows = [legacy_row(0, 'AAA', coin_type, '4', '25'), legacy_row(1, 'USDT', coin_type, '100')]
                self.assertEqual(pair_rows(rows), {})

    def test_old_coin_never_pairs_with_a_new_era_usdt_row(self):
        for settle in (False, True):
            with self.subTest(settle=settle):
                rows = [legacy_row(0, 'AAA', 'BUY', '4', '25'),
                        legacy_row(1, 'USDT', 'SELL', '100', settle=settle)]
                self.assertEqual(pair_rows(rows), {})


def manual_pairing_rows():
    return [
        legacy_row(0, 'AAA', 'BUY', '4', '25'),
        legacy_row(1, 'USDT', 'SELL', '100'),
        legacy_row(2, 'USDT', 'SELL', '100', settle=False),
        legacy_row(3, 'BBB', 'BUY', '2', '50', settle=True),
        legacy_row(4, 'USDT', 'BUY', '100'),
        legacy_row(5, 'CCC', 'BUY', '1', '100'),
        legacy_row(6, 'USDT', 'SELL', '100'),
    ]


class TestManualPairsPins(unittest.TestCase):
    def test_invalid_pairings_raise_with_the_pinned_reason(self):
        cases = {
            'new era cash row': ([pairing(0, 2, 'fee')], r'#0\+#2: harus BUY/SELL'),
            'new era coin row': ([pairing(3, 1, 'fee')], r'#3\+#1: harus BUY/SELL'),
            'same type': ([pairing(0, 4, 'fee')], r'#0\+#4: harus BUY/SELL'),
            'duplicate coin row': ([pairing(0, 1, 'fee'), pairing(0, 6, 'fee')], r'#0\+#6: baris sudah dipakai'),
            'duplicate cash row': ([pairing(0, 1, 'fee'), pairing(5, 1, 'fee')], r'#5\+#1: baris sudah dipakai'),
            'missing difference': ([{'coin_row': 0, 'cash_row': 1}], r'#0\+#1: difference harus'),
            'missing coin row': ([{'cash_row': 1, 'difference': 'fee'}], r'#None\+#1: baris tidak ada'),
            'difference is none': ([pairing(0, 1, None)], r'#0\+#1: difference harus'),
        }
        for name, (pairings, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(MigrationError, message):
                manual_pairs(manual_pairing_rows(), pairings)


class TestManualPairedDraftPins(unittest.TestCase):
    def test_coin_value_buy_keeps_the_coin_value_and_no_fee(self):
        draft = manual_paired_draft(legacy_row(0, 'AAA', 'BUY', '4', '25'), legacy_row(1, 'USDT', 'SELL', '103'),
                                    'coin_value')
        self.assertEqual((draft.event.type, draft.event.amount_usd, draft.event.fee_usd), ('BUY', D('100'), D('0')))
        self.assertEqual((draft.rule, draft.rows, draft.event.note),
                         ('manual-paired-buy', (0, 1), 'manual-paired-buy #0+1'))

    def test_fee_below_half_a_unit_rounds_to_zero(self):
        draft = manual_paired_draft(legacy_row(0, 'AAA', 'BUY', '4', '25'),
                                    legacy_row(1, 'USDT', 'SELL', '100.000000004'), 'fee')
        self.assertEqual(draft.event.fee_usd, 0)

    def test_sell_with_zero_usdt_received_has_fee_equal_to_amount(self):
        draft = manual_paired_draft(legacy_row(0, 'AAA', 'SELL', '4', '25'), legacy_row(1, 'USDT', 'BUY', '0'), 'fee')
        self.assertEqual((draft.event.type, draft.event.amount_usd, draft.event.fee_usd), ('SELL', D('100'), D('100')))


def new_era_drafts(*specs):
    return [single_row_draft(legacy_row(index, symbol, type, quantity, price, NEW, settle=True))
            for index, (symbol, type, quantity, price) in enumerate(specs)]


class TestSettleDustSellsPins(unittest.TestCase):
    def test_dust_undersell_is_raised_to_the_holding(self):
        drafts = new_era_drafts(('AAA', 'BUY', '1', '40'), ('AAA', 'SELL', '0.999999995', '44'))
        self.assertEqual(settle_dust_sells(drafts), 1)
        self.assertEqual((drafts[1].event.quantity, drafts[1].event.amount_usd), (D('1'), D('44')))

    def test_sell_far_above_the_holding_is_left_alone(self):
        drafts = new_era_drafts(('AAA', 'BUY', '1', '40'), ('AAA', 'SELL', '2', '44'))
        self.assertEqual(settle_dust_sells(drafts), 0)
        self.assertEqual(drafts[1].event.quantity, D('2'))

    def test_sell_without_holding_is_left_alone(self):
        drafts = new_era_drafts(('AAA', 'SELL', '0.000000005', '44'))
        self.assertEqual(settle_dust_sells(drafts), 0)
        self.assertEqual(drafts[0].event.quantity, D('0.000000005'))

    def test_holdings_are_tracked_per_asset_when_interleaved(self):
        drafts = new_era_drafts(('AAA', 'BUY', '1', '40'), ('BBB', 'BUY', '3', '7'),
                                ('AAA', 'SELL', '0.999999995', '44'), ('BBB', 'SELL', '3.000000004', '8'))
        self.assertEqual(settle_dust_sells(drafts), 2)
        self.assertEqual([d.event.quantity for d in drafts[2:]], [D('1'), D('3')])

    def test_amount_is_recomputed_from_the_holding_and_rounded(self):
        drafts = new_era_drafts(('AAA', 'BUY', '0.3', '33.33333333'), ('AAA', 'SELL', '0.300000006', '33.33333333'))
        self.assertEqual(drafts[1].event.amount_usd, D('10.00000020'))
        settle_dust_sells(drafts)
        self.assertEqual(drafts[1].event.amount_usd, D('10.00000000'))

    def test_difference_exactly_at_the_threshold_is_adjusted_and_one_tick_past_is_not(self):
        for sold, adjusted in (('1.00000001', 1), ('1.000000010000000001', 0)):
            with self.subTest(sold):
                drafts = new_era_drafts(('AAA', 'BUY', '1', '40'), ('AAA', 'SELL', sold, '40'))
                self.assertEqual(settle_dust_sells(drafts), adjusted)


class TestParsingPins(unittest.TestCase):
    def test_naive_timestamp_is_jakarta_time_converted_to_utc(self):
        self.assertEqual(parse_timestamp('2026-03-04T05:06:07'), datetime(2026, 3, 3, 22, 6, 7, tzinfo=timezone.utc))

    def test_explicit_offset_and_z_are_respected(self):
        self.assertEqual(parse_timestamp('2026-03-04T05:06:07+02:00'),
                         datetime(2026, 3, 4, 3, 6, 7, tzinfo=timezone.utc))
        self.assertEqual(parse_timestamp('2026-03-04T05:06:07Z'), datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc))
        self.assertEqual(parse_timestamp('2026-03-04T05:06:07Z').utcoffset(), timedelta(0))

    def test_unknown_type_is_parsed_and_rejected_during_conversion(self):
        book = legacy_book([row('USDT', 'DEPOSIT', 50.0, 1.0, NEW, settle=False)])
        book['transactions'].append(dict(book['transactions'][0], type='SWAP'))
        self.assertEqual(parse_book(book)[1].type, 'SWAP')
        with self.assertRaisesRegex(MigrationError, r'#1: SWAP USDT belum didukung'):
            migrate(book)

    def test_unknown_symbol_is_treated_as_a_coin(self):
        events, _ = migrate(legacy_book([row('USDT', 'DEPOSIT', 50.0, 1.0, NEW, settle=False),
                                         row('QQQZ', 'BUY', 2.0, 3.0, NEW, settle=True)]), reconciliation='accept')
        self.assertEqual((events[1]['event_type'], events[1]['asset']), ('BUY', 'QQQZ'))

    def test_missing_price_raises_key_error(self):
        book = legacy_book([row('USDT', 'DEPOSIT', 50.0, 1.0, NEW, settle=False)])
        del book['transactions'][0]['price']
        with self.assertRaises(KeyError):
            parse_book(book)

    def test_quantity_below_dust_is_kept_and_matches_the_book(self):
        book = legacy_book([row('USDT', 'DEPOSIT', 50.0, 1.0, NEW, settle=False),
                            row('AAA', 'BUY', 5e-9, 30.0, NEW, settle=True)])
        self.assertEqual(parse_book(book)[1].amount, D('5E-9'))
        events, report = migrate(book, reconciliation='accept')
        self.assertEqual((events[1]['quantity'], events[1]['amount_usd']), ('0.000000005000000000', '0.00000015'))
        self.assertEqual(report['comparison']['positions']['AAA']['quantity'],
                         {'replay': '0.000000005000000000', 'book': '0', 'match': True})
        self.assertTrue(report['matches'])

    def test_row_total_is_ignored(self):
        book = legacy_book(broad_rows())
        expected = migrate(book, reconciliation='accept')
        for transaction in book['transactions']:
            transaction['total'] = 987654.321
        self.assertEqual(migrate(book, reconciliation='accept'), expected)


def small_book():
    return legacy_book([row('USDT', 'DEPOSIT', 300.0, 1.0, NEW, settle=False),
                        row('AAA', 'BUY', 2.0, 40.0, NEW, settle=True)])


class TestBuildReportPins(unittest.TestCase):
    def test_asset_only_in_the_book_is_a_mismatch(self):
        book = small_book()
        book['holdings']['ZZZ'] = {'amount': 3.0, 'total_cost': 15.0}
        _, report = migrate(book)
        self.assertEqual(report['comparison']['positions']['ZZZ'],
                         {'quantity': {'replay': '0', 'book': '3.0', 'match': False},
                          'cost': {'replay': '0', 'book': '15.0', 'match': False}})
        self.assertEqual(report['mismatches'], ['ZZZ.quantity', 'ZZZ.cost'])

    def test_asset_only_in_the_replay_is_a_mismatch(self):
        book = small_book()
        del book['holdings']['AAA']
        _, report = migrate(book)
        self.assertEqual(report['comparison']['positions']['AAA'],
                         {'quantity': {'replay': '2.000000000000000000', 'book': '0', 'match': False},
                          'cost': {'replay': '80.00000000', 'book': '0', 'match': False}})
        self.assertEqual(report['mismatches'], ['AAA.quantity', 'AAA.cost'])

    def test_missing_total_cost_is_read_as_zero(self):
        book = small_book()
        del book['holdings']['AAA']['total_cost']
        _, report = migrate(book)
        self.assertEqual(report['comparison']['positions']['AAA']['cost'],
                         {'replay': '80.00000000', 'book': '0', 'match': False})
        self.assertEqual(report['mismatches'], ['AAA.cost'])

    def test_missing_capital_baseline_is_none(self):
        _, report = migrate(small_book())
        self.assertEqual(report['capital'], {'replay': '300.00000000', 'capital_baseline': None,
                                             'book_external_capital': '0'})

    def test_manual_fee_term_is_zero_in_coin_value_mode_and_the_fee_sum_in_fee_mode(self):
        for mode, fees, gap in (('coin_value', '0', '-5.25000000'), ('fee', '5.25000000', '0.00000000')):
            with self.subTest(mode):
                _, report = migrate(legacy_book(late_pair_rows()), reconciliation='accept',
                                    pairings=[pairing(1, 2, mode), pairing(3, 4, mode)])
                self.assertEqual((report['manual_pair_fees_usd'], report['reconciliation_cash_effect_usd']),
                                 (fees, gap))
                self.assertEqual(report['comparison']['realized_pnl_excluding_reconciliation'],
                                 {'replay': '15.00000000', 'book': '15.0', 'match': True})

    def test_reject_with_a_negative_gap_expects_the_difference(self):
        _, report = migrate(legacy_book(shortfall_rows()), reconciliation='reject')
        self.assertEqual(report['reconciliation_cash_effect_usd'], '-0.50000000')
        self.assertEqual(report['comparison']['cash'], {'replay': '471.50000000', 'book': '471.0', 'match': True,
                                                        'expected_difference': '-0.50000000'})
        self.assertEqual(report['mismatches'], [])


class TestReadJsonPins(unittest.TestCase):
    def test_floats_become_exact_decimals(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'numbers.json')
            with open(path, 'w', encoding='utf-8') as f:
                f.write('{"short": 0.1, "long": 0.12345678901234567, "huge": 1.5e300, "whole": 7}')
            numbers = read_json(path)
        self.assertEqual(numbers, {'short': D('0.1'), 'long': D('0.12345678901234567'),
                                   'huge': D('1.5E+300'), 'whole': 7})
        self.assertIsInstance(numbers['short'], D)
        self.assertEqual(str(numbers['long']), '0.12345678901234567')
        self.assertIsInstance(numbers['whole'], int)


class TestContractPins(unittest.TestCase):
    def test_microseconds_are_kept(self):
        moment = datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=timezone(timedelta(hours=7)))
        self.assertEqual(rfc3339_utc(moment), '2026-01-01T20:04:05.123456Z')
        book = legacy_book([row('USDT', 'DEPOSIT', 50.0, 1.0, '2026-10-05T09:00:00.250000', settle=False)])
        events, _ = migrate(book, reconciliation='accept')
        self.assertEqual(events[0]['occurred_at'], '2026-10-05T02:00:00.250000Z')

    def test_reverses_index_points_past_the_inserted_reconciliation_event(self):
        events, _ = migrate(legacy_book(shortfall_rows()), reconciliation='accept',
                            corrections=[{'row': 4, 'amount_usd': '1.25'}])
        self.assertEqual([e['event_type'] for e in events],
                         ['DEPOSIT', 'BUY', 'LOSS', 'DEPOSIT', 'LOSS', 'REVERSAL', 'LOSS'])
        self.assertEqual(events[2]['note'], 'selisih rekonsiliasi era lama')
        self.assertEqual(events[5]['reverses_index'], 4)
        self.assertEqual(events[4]['note'], 'loss #4: rugi uji')


class TestRepositoryIgnoresMigrationOutput(unittest.TestCase):
    def test_migration_outputs_are_ignored_by_git(self):
        repository = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if shutil.which('git') is None or not os.path.exists(os.path.join(repository, '.git')):
            self.skipTest('git is not available')
        names = ['legacy-events.json', 'migration-report.json', 'migration-out/events.json']
        result = subprocess.run(['git', 'check-ignore', *names], cwd=repository, capture_output=True, text=True)
        self.assertEqual(result.stdout.split(), names)


class TestEmptyBook(unittest.TestCase):
    def empty_book(self, cash):
        return {'transactions': [], 'holdings': {'USDT': {'amount': cash}}}

    def test_non_zero_cash_without_rows_is_a_migration_error(self):
        for decision in (None, 'accept'):
            with self.subTest(decision), self.assertRaisesRegex(MigrationError, '^buku kosong tapi kas tidak nol$'):
                migrate(self.empty_book(17.5), reconciliation=decision)

    def test_reject_and_zero_cash_still_give_no_events(self):
        self.assertEqual(migrate(self.empty_book(17.5), reconciliation='reject')[0], [])
        self.assertEqual(migrate(self.empty_book(0), reconciliation='accept')[0], [])

    def test_correction_on_an_empty_book_is_a_migration_error(self):
        with self.assertRaises(MigrationError):
            migrate(self.empty_book(0), [{'row': 0, 'amount_usd': '2'}], reconciliation='accept')


def correctable_book():
    return legacy_book([row('USDT', 'DEPOSIT', 100.0, 1.0, NEW, settle=False),
                        row('USDT', 'LOSS', 30.0, 0, NEW, settle=False, note='rugi uji')])


class TestCorrectionValidation(unittest.TestCase):
    def test_invalid_corrections_are_rejected_up_front(self):
        cases = {
            'not a list': ({'row': 1, 'amount_usd': '3'}, 'harus berupa daftar'),
            'not an object': (['row'], 'wajib punya row dan amount_usd'),
            'missing amount': ([{'row': 1}], 'wajib punya row dan amount_usd'),
            'missing row': ([{'amount_usd': '3'}], 'wajib punya row dan amount_usd'),
            'string row': ([{'row': '1', 'amount_usd': '3'}], 'row harus'),
            'decimal row': ([{'row': D('1.0'), 'amount_usd': '3'}], 'row harus'),
            'boolean row': ([{'row': True, 'amount_usd': '3'}], 'row harus'),
            'row that does not exist': ([{'row': 7, 'amount_usd': '3'}], 'row harus'),
            'zero': ([{'row': 1, 'amount_usd': '0'}], 'amount_usd harus'),
            'negative': ([{'row': 1, 'amount_usd': '-3.25'}], 'amount_usd harus'),
            'nan': ([{'row': 1, 'amount_usd': 'NaN'}], 'amount_usd harus'),
            'infinity': ([{'row': 1, 'amount_usd': 'Infinity'}], 'amount_usd harus'),
            'more than eight decimals': ([{'row': 1, 'amount_usd': '7.123456789'}], 'amount_usd harus'),
            'not a number': ([{'row': 1, 'amount_usd': 'tiga'}], 'amount_usd harus'),
            'null amount': ([{'row': 1, 'amount_usd': None}], 'amount_usd harus'),
        }
        for name, (corrections, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(MigrationError, message) as raised:
                migrate(correctable_book(), corrections, reconciliation='accept')
            self.assertNotIn('7.123', str(raised.exception))
            self.assertNotIn('3.25', str(raised.exception))

    def test_trailing_zeros_beyond_eight_places_are_still_accepted(self):
        events, _ = migrate(correctable_book(), [{'row': 1, 'amount_usd': '3.0000000000'}], reconciliation='accept')
        self.assertEqual(events[-1]['amount_usd'], '3.00000000')

    def test_two_corrections_for_the_same_row_are_rejected_by_the_oracle(self):
        corrections = [{'row': 1, 'amount_usd': '3'}, {'row': 1, 'amount_usd': '2'}]
        with self.assertRaisesRegex(MigrationError, r'^oracle menolak event #5 \(correction, baris lama \[\]\)$'):
            migrate(correctable_book(), corrections, reconciliation='accept')


def run_main(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = legacy.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


VALID_BOOK_TEXT = json.dumps({
    'transactions': [{'timestamp': NEW, 'symbol': 'USDT', 'type': 'DEPOSIT', 'amount': 4321.75,
                      'price': 1.0, 'settle_in_usdt': False}],
    'holdings': {'USDT': {'amount': 4321.75, 'total_cost': 4321.75}},
})


class TestCliErrors(unittest.TestCase):
    def assert_clean_failure(self, code, stdout, stderr):
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, '')
        self.assertTrue(stderr.strip())
        for secret in ('Traceback', '4321', '7391', 'nan', 'NaN'):
            self.assertNotIn(secret, stdout + stderr)

    def test_bad_inputs_fail_with_a_short_message_on_stderr(self):
        cases = {
            'invalid json': '{"transactions": [{"amount": 4321.75',
            'missing key': VALID_BOOK_TEXT.replace('"holdings"', '"saldo"'),
            'nan amount': VALID_BOOK_TEXT.replace('"amount": 4321.75, "price"', '"amount": NaN, "price"'),
            'bad timestamp': VALID_BOOK_TEXT.replace(NEW, 'bukan-tanggal-7391'),
        }
        for name, text in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                book_path = os.path.join(folder, 'book.json')
                with open(book_path, 'w', encoding='utf-8') as f:
                    f.write(text)
                self.assert_clean_failure(*run_main([book_path, os.path.join(folder, 'out'),
                                                     '--reconciliation', 'accept']))
                self.assertFalse(os.path.exists(os.path.join(folder, 'out')))

    def test_missing_book_file(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assert_clean_failure(*run_main([os.path.join(folder, 'absent.json'), os.path.join(folder, 'out')]))

    def test_symlinked_output_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            book_path = os.path.join(folder, 'book.json')
            target_path = os.path.join(folder, 'elsewhere.json')
            out_dir = os.path.join(folder, 'out')
            os.makedirs(out_dir)
            with open(book_path, 'w', encoding='utf-8') as f:
                f.write(VALID_BOOK_TEXT)
            with open(target_path, 'w', encoding='utf-8') as f:
                f.write('tetap')
            try:
                os.symlink(target_path, os.path.join(out_dir, 'migration-report.json'))
            except (OSError, NotImplementedError):
                self.skipTest('symlink creation is not permitted here')
            code, stdout, stderr = run_main([book_path, out_dir, '--reconciliation', 'accept'])
            self.assert_clean_failure(code, stdout, stderr)
            self.assertIn('symlink', stderr)
            with open(target_path, encoding='utf-8') as f:
                self.assertEqual(f.read(), 'tetap')
            self.assertFalse(os.path.exists(os.path.join(out_dir, 'legacy-events.json')))

    def test_failed_events_write_leaves_no_report_and_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as folder:
            book_path = os.path.join(folder, 'book.json')
            out_dir = os.path.join(folder, 'out')
            os.makedirs(os.path.join(out_dir, 'legacy-events.json'))
            with open(book_path, 'w', encoding='utf-8') as f:
                f.write(VALID_BOOK_TEXT)
            self.assert_clean_failure(*run_main([book_path, out_dir, '--reconciliation', 'accept']))
            self.assertEqual(os.listdir(out_dir), ['legacy-events.json'])

    def test_book_over_the_size_cap_is_refused_before_reading(self):
        with tempfile.TemporaryDirectory() as folder:
            book_path = os.path.join(folder, 'book.json')
            with open(book_path, 'wb') as f:
                f.truncate(legacy.MAX_BOOK_BYTES + 1)
            code, stdout, stderr = run_main([book_path, os.path.join(folder, 'out'), '--reconciliation', 'accept'])
            self.assert_clean_failure(code, stdout, stderr)
            self.assertIn('50 MB', stderr)
            self.assertFalse(os.path.exists(os.path.join(folder, 'out')))


def snapshot(folder):
    files = {}
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        with open(path, 'rb') as f:
            files[name] = (f.read(), os.stat(path).st_mtime_ns)
    return files


class TestOutputGuard(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.out_dir = os.path.join(self.folder, 'out')
        self.book_path = self.write_book('book.json', VALID_BOOK_TEXT)
        code, _, _ = run_main([self.book_path, self.out_dir, '--reconciliation', 'accept'])
        self.assertEqual(code, 0)

    def write_book(self, name, text):
        path = os.path.join(self.folder, name)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        return path

    def assert_refused_without_changes(self, argv):
        before = snapshot(self.out_dir)
        code, stdout, stderr = run_main(argv)
        self.assertEqual((code, stdout), (1, ''))
        self.assertIn('folder output berisi hasil run lain yang berbeda', stderr)
        self.assertEqual(snapshot(self.out_dir), before)

    def test_identical_rerun_succeeds_without_touching_the_files(self):
        before = snapshot(self.out_dir)
        code, _, stderr = run_main([self.book_path, self.out_dir, '--reconciliation', 'accept'])
        self.assertEqual((code, stderr), (0, ''))
        self.assertEqual(snapshot(self.out_dir), before)

    def test_differing_rerun_is_refused_and_leaves_the_files_alone(self):
        other_book = self.write_book('other.json', VALID_BOOK_TEXT.replace('4321.75', '1234.5'))
        self.assert_refused_without_changes([other_book, self.out_dir, '--reconciliation', 'accept'])

    def test_run_without_decision_next_to_existing_events_is_refused(self):
        os.remove(os.path.join(self.out_dir, 'migration-report.json'))
        self.assert_refused_without_changes([self.book_path, self.out_dir])


if __name__ == '__main__':
    unittest.main()
