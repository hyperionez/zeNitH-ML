"""
Test oracle ledger (Decimal): invariant eksak di riwayat acak, kecocokan dengan
tracker lama (float), fee, REVERSAL, dan penolakan riwayat yang tidak sah.

Semua angka karangan. Tidak menyentuh jaringan maupun data asli.
"""
import json
import os
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal as D

from crypto_analyzer.oracle import fixtures
from crypto_analyzer.oracle.fixtures import COINS, random_history
from crypto_analyzer.oracle.ledger import Event, LedgerError, replay, swap, trade
from crypto_analyzer.portofolio.tracker import PortofolioTracker

SEEDS = range(40)
# shortcut: dibaca dari folder BE di sebelah, dilewati kalau tidak ada (mis. CI);
# ganti ke vendor/spec/ lewat sync-spec.sh begitu BE punya tag rilis (plan §3.1).
SPEC_FIXTURES_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'portofolio-be',
                                 'spec', 'fixtures')
V2_TYPES = ('FIAT_BUY', 'FIAT_SELL', 'AIRDROP', 'COIN_LOSS')


class TestFixture(unittest.TestCase):
    def test_isi_fixture(self):
        cases = fixtures.build()['cases']
        self.assertEqual(fixtures.build()['cases'], cases)          # deterministik
        valid = [c for c in cases if c['expected'] is not None]
        events = [e for c in valid for e in c['events']]
        # Fixture harus menjangkau yang tidak dikenal tracker lama.
        self.assertTrue(any(e['type'] == 'REVERSAL' for e in events))
        self.assertTrue(any(e['fee_usd'] != '0.00000000' for e in events))
        self.assertTrue(any(c['expected']['positions'] for c in valid))
        for event_type in V2_TYPES:
            self.assertTrue(any(e['type'] == event_type for e in events), event_type)
        invalid_cases = {**fixtures._invalid_cases(), **fixtures._v2_invalid_cases()}
        for name, bad in invalid_cases.items():
            with self.subTest(name=name), self.assertRaises(LedgerError):
                replay(bad)

    def test_v2_memuat_semua_kasus_v1_tanpa_perubahan(self):
        v1_cases = fixtures.build(1)['cases']
        self.assertEqual(fixtures.build(2)['cases'][:len(v1_cases)], v1_cases)

    def test_sama_dengan_file_di_spec(self):
        for version in (1, 2):
            path = os.path.join(SPEC_FIXTURES_DIR, f'ledger-v{version}.json')
            if not os.path.exists(path):
                self.skipTest(f'{path} tidak ada di sebelah repo ini')
            with self.subTest(version=version), open(path, encoding='utf-8') as f:
                raw_text = f.read()
                built = fixtures.build(version)
                self.assertEqual(json.loads(raw_text), built)
                expected_text = json.dumps(built, ensure_ascii=False, indent=1) + '\n'
                self.assertEqual(raw_text.encode(), expected_text.encode())

    def test_fixture_v3_deterministic_and_complete(self):
        first_build = fixtures.build(3)
        second_build = fixtures.build(3)
        self.assertEqual(first_build['ledger_version'], 3)
        self.assertEqual(
            json.dumps(first_build, ensure_ascii=False, indent=1).encode(),
            json.dumps(second_build, ensure_ascii=False, indent=1).encode(),
        )
        v2_cases = fixtures.build(2)['cases']
        self.assertEqual(first_build['cases'][:len(v2_cases)], v2_cases)
        cases_by_name = {case['name']: case for case in first_build['cases']}
        for seed in fixtures.V3_FIXTURE_SEEDS:
            case = cases_by_name[f'v3-acak-{seed}']
            self.assertIsNotNone(case['expected'])
            self.assertTrue(any(item['type'] == 'SWAP' for item in case['events']), seed)
        for name, history_events in fixtures._v3_example_histories().items():
            with self.subTest(example=name):
                state = replay(history_events)
                self.assertEqual(state.cost_basis, state.capital + state.realized_pnl)
                self.assertEqual(cases_by_name[name]['expected'], fixtures._state_json(state))
        for name, bad_events in fixtures._v3_invalid_cases().items():
            with self.subTest(invalid=name):
                self.assertIsNone(cases_by_name[f'ditolak-{name}']['expected'])
                with self.assertRaises(LedgerError):
                    replay(bad_events)

    def test_fixture_build_rejects_unsupported_versions(self):
        for unsupported in (0, 4, 99, True, False, '3'):
            with self.subTest(version=unsupported), self.assertRaises(ValueError):
                fixtures.build(unsupported)


class TestInvariantOracle(unittest.TestCase):
    def test_buku_imbang_eksak_di_setiap_langkah(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                # extras: fee dan REVERSAL ikut diuji, bergantian per seed.
                events = random_history(seed, extras=seed % 2 == 1)
                for n in range(1, len(events) + 1):
                    s = replay(events[:n])
                    # == tanpa toleransi: Decimal, bukan float.
                    self.assertEqual(s.cost_basis, s.capital + s.realized_pnl)
                    self.assertGreaterEqual(s.cash, 0)

    def test_buku_imbang_dengan_tipe_v2(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                events = random_history(seed, extras=True, v2_types=True)
                for n in range(1, len(events) + 1):
                    s = replay(events[:n])
                    self.assertEqual(s.cost_basis, s.capital + s.realized_pnl)
                    self.assertGreaterEqual(s.cash, 0)

    def test_exact_book_and_valuation_invariants_with_v3_types(self):
        market_prices = {'AAA': D('12.34'), 'BBB': D('56.78'), 'CCC': D('90.12')}
        for seed in SEEDS:
            with self.subTest(seed=seed):
                events = random_history(seed, extras=True, v2_types=True, v3_types=True)
                for step in range(1, len(events) + 1):
                    state = replay(events[:step])
                    self.assertEqual(state.cost_basis, state.capital + state.realized_pnl)
                    self.assertGreaterEqual(state.cash, D(0))
                    for position in state.positions.values():
                        self.assertGreater(position.qty, D(0))
                        self.assertGreater(position.cost, D(0))
                    market_value = state.cash + sum(
                        (position.qty * market_prices[asset]
                         for asset, position in state.positions.items()),
                        D(0),
                    )
                    unrealized_pnl = sum(
                        (position.qty * market_prices[asset] - position.cost
                         for asset, position in state.positions.items()),
                        D(0),
                    )
                    self.assertEqual(market_value, state.cost_basis + unrealized_pnl)
                    self.assertEqual(
                        market_value - state.capital,
                        state.realized_pnl + unrealized_pnl,
                    )

    def test_replay_deterministik(self):
        events = random_history(7)
        self.assertEqual(replay(events), replay(events))


class TestCocokDenganTrackerLama(unittest.TestCase):
    """Differential test: aturan yang sama, dua implementasi, hasil harus sama."""

    def test_riwayat_acak(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                events = random_history(seed)
                path = os.path.join(tempfile.mkdtemp(), 'p.json')
                t = PortofolioTracker(path)
                for e in events:
                    if e.type in ('BUY', 'SELL'):
                        t.add_transaction(e.asset, e.type, float(e.quantity), float(e.price_usd))
                    elif e.type in ('DEPOSIT', 'WITHDRAW'):
                        t.add_transaction('USDT', e.type, float(e.amount_usd), 1.0)
                    elif e.type == 'LOSS':
                        t.record_loss(float(e.amount_usd), e.note)
                    else:
                        t.record_profit(float(e.amount_usd), e.note)
                os.remove(path)

                s, p = replay(events), t.portofolio
                h = p['holdings']
                self.assertAlmostEqual(float(s.cash), h['USDT']['amount'], delta=1e-6)
                self.assertAlmostEqual(float(s.capital), p['external_capital'], delta=1e-6)
                self.assertAlmostEqual(float(s.realized_pnl), p['realized_pnl_total'], delta=1e-6)
                for coin in COINS:
                    pos = s.positions.get(coin)
                    old = h.get(coin, {})
                    self.assertAlmostEqual(float(pos.qty) if pos else 0, old.get('amount', 0), delta=1e-6)
                    self.assertAlmostEqual(float(pos.cost) if pos else 0, old.get('total_cost', 0), delta=1e-6)


class TestFee(unittest.TestCase):
    def test_fee_langsung_jadi_rugi_tidak_masuk_cost_basis(self):
        s = replay([Event(1, 'DEPOSIT', D('1000')),
                    trade(2, 'BUY', 'AAA', D('10'), D('10'), fee_usd=D('1'))])
        self.assertEqual(s.positions['AAA'].cost, D('100'))
        self.assertEqual(s.cash, D('899'))
        self.assertEqual(s.realized_pnl, D('-1'))

        s = replay([Event(1, 'DEPOSIT', D('1000')),
                    trade(2, 'BUY', 'AAA', D('10'), D('10'), fee_usd=D('1')),
                    trade(3, 'SELL', 'AAA', D('10'), D('12'), fee_usd=D('2'))])
        self.assertEqual(s.cash, D('1017'))                 # 899 + 120 - 2
        self.assertEqual(s.realized_pnl, D('17'))           # +20 untung, -3 fee
        self.assertEqual(s.positions, {})
        self.assertEqual(s.cost_basis, s.capital + s.realized_pnl)

    def test_jual_sebagian_membulatkan_cost_sekali(self):
        # cost 100 atas 3 unit: 1 unit melepas 33.33333333, sisanya 66.66666667.
        s = replay([Event(1, 'DEPOSIT', D('1000')),
                    trade(2, 'BUY', 'AAA', D('3'), D('33.33333333')),
                    trade(3, 'BUY', 'AAA', D('0.00000001'), D('1')),
                    trade(4, 'SELL', 'AAA', D('1'), D('40'))])
        self.assertEqual(s.cost_basis, s.capital + s.realized_pnl)


class TestReversal(unittest.TestCase):
    BASE = [Event(1, 'DEPOSIT', D('1000')),
            trade(2, 'BUY', 'AAA', D('10'), D('10')),
            trade(3, 'BUY', 'AAA', D('10'), D('30'))]

    def test_event_yang_direverse_dianggap_tidak_pernah_terjadi(self):
        s = replay(self.BASE + [Event(4, 'REVERSAL', note='salah input', reverses_seq=3)])
        self.assertEqual(s, replay(self.BASE[:2]))

    def test_reverse_dua_kali_ditolak(self):
        with self.assertRaises(LedgerError):
            replay(self.BASE + [Event(4, 'REVERSAL', note='x', reverses_seq=3),
                                Event(5, 'REVERSAL', note='x', reverses_seq=3)])

    def test_reversal_tidak_bisa_direverse(self):
        with self.assertRaises(LedgerError):
            replay(self.BASE + [Event(4, 'REVERSAL', note='x', reverses_seq=3),
                                Event(5, 'REVERSAL', note='x', reverses_seq=4)])

    def test_reversal_yang_membuat_riwayat_mustahil_ditolak(self):
        # Tanpa setoran #1, pembelian #2 tidak punya kas.
        with self.assertRaises(LedgerError):
            replay(self.BASE + [Event(4, 'REVERSAL', note='x', reverses_seq=1)])

    def test_sasaran_harus_sudah_ada(self):
        with self.assertRaises(LedgerError):
            replay(self.BASE + [Event(4, 'REVERSAL', note='x', reverses_seq=9)])


class TestTipeV2(unittest.TestCase):
    def state_after(self, step):
        return replay(fixtures._v2_example_history()[:step])

    def test_fiat_buy_menambah_modal_bukan_mengurangi_kas(self):
        s = self.state_after(2)
        self.assertEqual(s.cash, D('100'))
        self.assertEqual(s.capital, D('160.5'))
        self.assertEqual(s.realized_pnl, D('-0.5'))
        self.assertEqual(s.positions['AAA'].cost, D('60'))

    def test_airdrop_diakui_sebagai_pendapatan_di_nilai_pasar(self):
        s = self.state_after(3)
        self.assertEqual(s.positions['BBB'].cost, D('8.75'))
        self.assertEqual(s.realized_pnl, D('8.25'))

    def test_fiat_sell_mengurangi_modal_dan_merealisasi_untung(self):
        s = self.state_after(4)
        self.assertEqual(s.cash, D('100'))
        self.assertEqual(s.capital, D('130.75'))
        self.assertEqual(s.realized_pnl, D('18'))
        self.assertEqual(s.positions['AAA'].cost, D('40'))

    def test_coin_loss_merugikan_sebesar_cost_yang_hilang(self):
        s = self.state_after(6)
        self.assertEqual(s.realized_pnl, D('-0.75'))
        self.assertEqual(s.positions['AAA'].qty, D('1.5'))
        self.assertNotIn('BBB', s.positions)
        self.assertEqual(s.cost_basis, s.capital + s.realized_pnl)


class TestRiwayatTidakSahDitolak(unittest.TestCase):
    def tolak(self, *events):
        with self.assertRaises(LedgerError):
            replay([Event(1, 'DEPOSIT', D('100')), *events])

    def test_seq_berlubang(self):
        self.tolak(Event(3, 'DEPOSIT', D('1')))

    def test_loss_tanpa_note(self):
        self.tolak(Event(2, 'LOSS', D('1')))
        self.tolak(Event(2, 'LOSS', D('1'), note='  '))

    def test_tarik_melebihi_kas(self):
        self.tolak(Event(2, 'WITHDRAW', D('100.00000001')))

    def test_beli_melebihi_kas_termasuk_fee(self):
        self.tolak(trade(2, 'BUY', 'AAA', D('10'), D('10'), fee_usd=D('0.01')))

    def test_jual_melebihi_yang_dipegang(self):
        self.tolak(trade(2, 'BUY', 'AAA', D('1'), D('10')),
                   trade(3, 'SELL', 'AAA', D('1.000000000000000001'), D('10')))

    def test_float_dan_nilai_tidak_positif(self):
        self.tolak(Event(2, 'DEPOSIT', 1.5))
        self.tolak(Event(2, 'DEPOSIT', D('0')))
        self.tolak(Event(2, 'DEPOSIT', D('NaN')))

    def test_usd_lebih_dari_8_desimal(self):
        self.tolak(Event(2, 'DEPOSIT', D('1.000000001')))

    def test_amount_harus_sama_dengan_qty_kali_harga(self):
        self.tolak(Event(2, 'BUY', D('99'), 'AAA', D('10'), D('10')))


class TestSwapAccounting(unittest.TestCase):
    def assert_exact_invariants(self, state, prices):
        self.assertEqual(state.cost_basis, state.capital + state.realized_pnl)
        market_value = state.cash + sum(
            (position.qty * prices[asset] for asset, position in state.positions.items()),
            D(0),
        )
        unrealized_pnl = sum(
            (position.qty * prices[asset] - position.cost
             for asset, position in state.positions.items()),
            D(0),
        )
        self.assertEqual(market_value, state.cost_basis + unrealized_pnl)
        self.assertEqual(market_value - state.capital, state.realized_pnl + unrealized_pnl)

    def test_full_swap_with_fee(self):
        opening = [Event(1, 'DEPOSIT', D(1000)), trade(2, 'BUY', 'ETH', D(1), D(1000))]
        state = replay(opening + [swap(3, 'ETH', D(1), 'BTC', D('0.01996'), D(1200), D('2.4'))])
        self.assertEqual(state.cash, D(0))
        self.assertEqual(state.capital, D(1000))
        self.assertEqual(state.realized_pnl, D('197.60'))
        self.assertNotIn('ETH', state.positions)
        self.assertEqual(state.positions['BTC'].qty, D('0.01996'))
        self.assertEqual(state.positions['BTC'].cost, D('1197.60'))
        self.assert_exact_invariants(state, {'BTC': D(62000)})

    def test_full_swap_without_fee(self):
        opening = [Event(1, 'DEPOSIT', D(1000)), trade(2, 'BUY', 'ETH', D(1), D(1000))]
        state = replay(opening + [swap(3, 'ETH', D(1), 'BTC', D('0.01996'), D(1200))])
        self.assertEqual(state.cash, D(0))
        self.assertEqual(state.capital, D(1000))
        self.assertEqual(state.realized_pnl, D(200))
        self.assertNotIn('ETH', state.positions)
        self.assertEqual(state.positions['BTC'].qty, D('0.01996'))
        self.assertEqual(state.positions['BTC'].cost, D(1200))
        self.assert_exact_invariants(state, {'BTC': D(61000)})

    def test_partial_swap_to_new_and_existing_positions(self):
        events = [
            Event(1, 'DEPOSIT', D(1000)),
            trade(2, 'BUY', 'ETH', D('0.3'), D(1000)),
            trade(3, 'BUY', 'BTC', D('0.004'), D(60000), D('0.12')),
            swap(4, 'ETH', D('0.1'), 'SOL', D(2), D(120), D('0.5')),
            swap(5, 'ETH', D('0.1'), 'BTC', D('0.0018'), D('108.33'), D('0.1'),
                 note='partial conversion'),
        ]
        state = replay(events)
        self.assertEqual(state.cash, D('459.88'))
        self.assertEqual(state.capital, D(1000))
        self.assertEqual(state.positions['ETH'].qty, D('0.1'))
        self.assertEqual(state.positions['ETH'].cost, D(100))
        self.assertEqual(state.positions['SOL'].qty, D(2))
        self.assertEqual(state.positions['SOL'].cost, D('119.5'))
        self.assertEqual(state.positions['BTC'].qty, D('0.0058'))
        self.assertEqual(state.positions['BTC'].cost, D('348.23'))
        self.assertEqual(state.realized_pnl, D('27.61'))
        self.assert_exact_invariants(state, {'ETH': D(1100), 'SOL': D(70), 'BTC': D(63000)})

    def test_chained_swaps_and_unicode_symbol(self):
        chained = fixtures._v3_example_histories()['v3-swap-berantai']
        for step in range(1, len(chained) + 1):
            state = replay(chained[:step])
            self.assertEqual(state.cost_basis, state.capital + state.realized_pnl)
            self.assertEqual(state.cash, D(1000) if step == 1 else D(0))
            self.assertEqual(state.capital, D(1000))
        final_chained = replay(chained)
        self.assertNotIn('CCC', final_chained.positions)
        self.assertEqual(final_chained.positions['BBB'].qty, D(250))
        self.assertEqual(final_chained.positions['ETH'].qty, D('0.35'))
        self.assertEqual(final_chained.positions['ETH'].cost, D(430))
        self.assert_exact_invariants(final_chained, {'BBB': D(3), 'ETH': D(1300)})

        unicode_events = fixtures._v3_example_histories()['v3-swap-unicode']
        unicode_state = replay(unicode_events)
        self.assertEqual(unicode_state.positions['ETH'].qty, D('0.5'))
        self.assertEqual(unicode_state.positions['ETH'].cost, D(500))
        self.assertEqual(unicode_state.positions['牛来'].qty, D(2500))
        self.assertEqual(unicode_state.positions['牛来'].cost, D('649.35'))
        self.assertEqual(unicode_state.realized_pnl, D('149.35'))
        self.assert_exact_invariants(unicode_state, {'ETH': D(1300), '牛来': D('0.3')})

    def test_swap_then_sell_uses_acquired_cost(self):
        events = fixtures._v3_example_histories()['v3-swap-lalu-jual-tujuan']
        state = replay(events)
        self.assertEqual(state.positions['BTC'].qty, D('0.00998'))
        self.assertEqual(state.positions['BTC'].cost, D('598.80'))
        self.assertEqual(state.cash, D('648.05'))
        self.assertEqual(state.realized_pnl, D('246.85'))
        self.assert_exact_invariants(state, {'BTC': D(66000)})

    def test_reversal_of_swap_restores_prior_state(self):
        opening = [Event(1, 'DEPOSIT', D(1000)), trade(2, 'BUY', 'ETH', D(1), D(1000))]
        reversed_history = opening + [
            swap(3, 'ETH', D(1), 'BTC', D('0.01996'), D(1200), D('2.4')),
            Event(4, 'REVERSAL', note='wrong swap', reverses_seq=3),
        ]
        state = replay(reversed_history)
        self.assertEqual(state, replay(opening))
        self.assertNotIn('BTC', state.positions)
        self.assertEqual(state.positions['ETH'].qty, D(1))
        self.assertEqual(state.positions['ETH'].cost, D(1000))
        self.assertEqual(state.realized_pnl, D(0))

    def test_reversal_of_swap_violating_subsequent_sale_is_rejected(self):
        opening = [Event(1, 'DEPOSIT', D(1000)), trade(2, 'BUY', 'ETH', D(1), D(1000))]
        impossible = opening + [
            swap(3, 'ETH', D(1), 'BTC', D('0.01996'), D(1200), D('2.4')),
            trade(4, 'SELL', 'BTC', D('0.01996'), D(65000)),
            Event(5, 'REVERSAL', note='undo swap', reverses_seq=3),
        ]
        with self.assertRaises(LedgerError):
            replay(impossible)

    def test_partial_swap_half_even_usd_rounding_and_18_decimal_quantities(self):
        one_third = replay([
            Event(1, 'DEPOSIT', D(100)),
            trade(2, 'BUY', 'AAA', D(2), D('33.33333333')),
            trade(3, 'BUY', 'AAA', D(1), D('33.33333334')),
            swap(4, 'AAA', D(1), 'BBB', D('0.123456789012345678'), D(40), D('0.00000001')),
        ])
        self.assertEqual(one_third.positions['BBB'].qty, D('0.123456789012345678'))
        self.assertEqual(one_third.positions['BBB'].cost, D('39.99999999'))
        self.assertEqual(one_third.positions['AAA'].cost, D('66.66666667'))
        self.assertEqual(one_third.realized_pnl, D('6.66666666'))
        self.assertEqual(one_third.cost_basis, one_third.capital + one_third.realized_pnl)

        tie_even_down = replay([
            Event(1, 'DEPOSIT', D(10)),
            trade(2, 'BUY', 'AAA', D(1), D('0.00000002')),
            trade(3, 'BUY', 'AAA', D(1), D('0.00000003')),
            swap(4, 'AAA', D(1), 'BBB', D('0.000000000000000001'), D('0.00000010')),
        ])
        self.assertEqual(tie_even_down.positions['AAA'].cost, D('0.00000003'))
        self.assertEqual(tie_even_down.realized_pnl, D('0.00000008'))
        self.assertEqual(tie_even_down.cost_basis, tie_even_down.capital + tie_even_down.realized_pnl)

        tie_even_up = replay([
            Event(1, 'DEPOSIT', D(10)),
            trade(2, 'BUY', 'AAA', D(1), D('0.00000003')),
            trade(3, 'BUY', 'AAA', D(1), D('0.00000004')),
            swap(4, 'AAA', D(1), 'BBB', D('0.000000000000000001'), D('0.00000010')),
        ])
        self.assertEqual(tie_even_up.positions['AAA'].cost, D('0.00000003'))
        self.assertEqual(tie_even_up.realized_pnl, D('0.00000006'))
        self.assertEqual(tie_even_up.cost_basis, tie_even_up.capital + tie_even_up.realized_pnl)

    def test_swap_at_loss_and_exact_valuation_identity(self):
        state = replay([
            Event(1, 'DEPOSIT', D(1000)),
            trade(2, 'BUY', 'ETH', D(1), D(1000)),
            swap(3, 'ETH', D(1), 'BTC', D('0.015'), D(800), D('1.5')),
        ])
        self.assertEqual(state.realized_pnl, D('-201.5'))
        self.assertEqual(state.positions['BTC'].cost, D('798.5'))
        self.assertEqual(state.cash, D(0))
        self.assert_exact_invariants(state, {'BTC': D(50000)})


class TestSwapValidation(unittest.TestCase):
    def setUp(self):
        self.opening = [Event(1, 'DEPOSIT', D(1000)), trade(2, 'BUY', 'ETH', D(1), D(1000))]
        self.valid_swap = swap(3, 'ETH', D(1), 'BTC', D('0.01996'), D(1200), D('2.4'))

    def reject(self, candidate):
        with self.assertRaises(LedgerError):
            replay(self.opening + [candidate])

    def test_invalid_swap_fields_and_rules_are_rejected(self):
        invalid_candidates = {
            'missing_asset': replace(self.valid_swap, asset=None),
            'empty_asset': replace(self.valid_swap, asset=''),
            'missing_to_asset': replace(self.valid_swap, to_asset=None),
            'empty_to_asset': replace(self.valid_swap, to_asset=''),
            'usdt_as_source': replace(self.valid_swap, asset='USDT'),
            'usdt_as_target': replace(self.valid_swap, to_asset='USDT'),
            'same_asset': replace(self.valid_swap, to_asset='ETH'),
            'missing_quantity': replace(self.valid_swap, quantity=None),
            'zero_quantity': replace(self.valid_swap, quantity=D(0)),
            'negative_quantity': replace(self.valid_swap, quantity=D('-0.1')),
            'quantity_over_18_decimals': replace(self.valid_swap, quantity=D('0.1234567890123456789')),
            'missing_to_quantity': replace(self.valid_swap, to_quantity=None),
            'zero_to_quantity': replace(self.valid_swap, to_quantity=D(0)),
            'negative_to_quantity': replace(self.valid_swap, to_quantity=D('-0.01')),
            'to_quantity_over_18_decimals': replace(
                self.valid_swap, to_quantity=D('0.0199600000000000001'),
            ),
            'to_quantity_float': replace(self.valid_swap, to_quantity=0.02),
            'to_quantity_nan': replace(self.valid_swap, to_quantity=D('NaN')),
            'price_usd_set': replace(self.valid_swap, price_usd=D(1200)),
            'price_usd_zero': replace(self.valid_swap, price_usd=D(0)),
            'reverses_seq_set': replace(self.valid_swap, reverses_seq=1),
            'amount_zero': replace(self.valid_swap, amount_usd=D(0), fee_usd=D(0)),
            'amount_negative': replace(self.valid_swap, amount_usd=D(-1), fee_usd=D(0)),
            'amount_over_8_decimals': replace(self.valid_swap, amount_usd=D('1200.000000001')),
            'fee_equal_amount': replace(self.valid_swap, fee_usd=D(1200)),
            'fee_exceeds_amount': replace(self.valid_swap, fee_usd=D('1200.00000001')),
            'fee_negative': replace(self.valid_swap, fee_usd=D('-0.01')),
            'fee_over_8_decimals': replace(self.valid_swap, fee_usd=D('0.000000001')),
            'fee_float': replace(self.valid_swap, fee_usd=1.0),
            'fee_nan': replace(self.valid_swap, fee_usd=D('NaN')),
            'insufficient_quantity': replace(self.valid_swap, quantity=D('1.000000000000000001')),
            'unheld_source_asset': replace(self.valid_swap, asset='SOL'),
        }
        for label, candidate in invalid_candidates.items():
            with self.subTest(case=label):
                self.reject(candidate)

    def test_legacy_eleven_event_types_reject_swap_fields(self):
        legacy_events = {
            'DEPOSIT': Event(3, 'DEPOSIT', D(10)),
            'WITHDRAW': Event(3, 'WITHDRAW', D(10)),
            'BUY': trade(3, 'BUY', 'BTC', D('0.01'), D(1000)),
            'SELL': trade(3, 'SELL', 'ETH', D('0.5'), D(1000)),
            'LOSS': Event(3, 'LOSS', D(10), note='loss'),
            'PROFIT': Event(3, 'PROFIT', D(10), note='profit'),
            'REVERSAL': Event(3, 'REVERSAL', note='undo', reverses_seq=2),
            'FIAT_BUY': trade(3, 'FIAT_BUY', 'BTC', D('0.01'), D(1000)),
            'FIAT_SELL': trade(3, 'FIAT_SELL', 'ETH', D('0.5'), D(1000)),
            'AIRDROP': replace(trade(3, 'AIRDROP', 'SOL', D(1), D(100)), note='airdrop'),
            'COIN_LOSS': replace(trade(3, 'COIN_LOSS', 'ETH', D('0.1'), D(1000)), note='lost'),
        }
        self.assertEqual(len(legacy_events), 11)
        for event_type, base_event in legacy_events.items():
            with self.subTest(event_type=event_type, field='to_asset'):
                self.reject(replace(base_event, to_asset='BTC'))
            with self.subTest(event_type=event_type, field='to_quantity'):
                self.reject(replace(base_event, to_quantity=D(1)))


if __name__ == '__main__':
    unittest.main()
