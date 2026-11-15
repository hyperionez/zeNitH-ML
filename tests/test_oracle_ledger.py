"""
Test oracle ledger (Decimal): invariant eksak di riwayat acak, kecocokan dengan
tracker lama (float), fee, REVERSAL, dan penolakan riwayat yang tidak sah.

Semua angka karangan. Tidak menyentuh jaringan maupun data asli.
"""
import json
import os
import tempfile
import unittest
from decimal import Decimal as D

from crypto_analyzer.oracle import fixtures
from crypto_analyzer.oracle.fixtures import COINS, random_history
from crypto_analyzer.oracle.ledger import Event, LedgerError, replay, trade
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
                self.assertEqual(json.load(f), fixtures.build(version))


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


if __name__ == '__main__':
    unittest.main()
