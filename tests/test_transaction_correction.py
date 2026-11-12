"""
Test koreksi riwayat transaksi: correct_transaction / delete_transaction
membangun ulang holdings dari riwayat. Memakai file sementara, tanpa jaringan:

    python -m unittest tests.test_transaction_correction
"""
import json
import os
import shutil
import tempfile
import unittest

from crypto_analyzer.portofolio.tracker import PortofolioTracker
from crypto_analyzer.utils.validators import ValidationError


class KoreksiTestCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, 'pf.json')
        self.t = PortofolioTracker(self.path)
        self.t.add_transaction('USDT', 'DEPOSIT', 1000.0, 1.0)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def h(self, coin):
        return self.t.portofolio['holdings'][coin]

    def saved(self):
        with open(self.path, encoding='utf-8') as f:
            return json.load(f)


class TestCorrectTransaction(KoreksiTestCase):
    def test_amount_price_tertukar(self):
        # Kasus ALGO: 1000 ALGO @ 0.1 tercatat sebagai 0.1 ALGO @ 1000.
        self.t.add_transaction('ALGO', 'BUY', 0.1, 1000.0)
        self.t.correct_transaction(1, amount=1000.0, price=0.1)
        self.assertAlmostEqual(self.h('ALGO')['amount'], 1000.0)
        self.assertAlmostEqual(self.h('ALGO')['avg_entry'], 0.1)
        self.assertAlmostEqual(self.h('USDT')['amount'], 900.0)    # total sama, kas tidak berubah

    def test_harga_beli_salah_ikut_memperbaiki_realized_pnl_sesudahnya(self):
        self.t.add_transaction('SUI', 'BUY', 100.0, 2.0)      # seharusnya @ 1.0
        self.t.add_transaction('SUI', 'SELL', 50.0, 1.5)      # tercatat rugi 25
        self.t.correct_transaction(1, price=1.0)
        self.assertAlmostEqual(self.h('SUI')['realized_pnl'], 25.0)   # jadi untung 25
        self.assertAlmostEqual(self.t.portofolio['realized_pnl_total'], 25.0)
        self.assertAlmostEqual(self.h('USDT')['amount'], 1000 - 100 + 75)

    def test_nilai_lama_tersimpan_dan_file_disimpan(self):
        self.t.add_transaction('SUI', 'BUY', 10.0, 1.0)
        self.t.correct_transaction(1, amount=20.0)
        tx = self.saved()['transactions'][1]
        self.assertEqual(tx['amount'], 20.0)
        self.assertEqual(tx['total'], 20.0)
        self.assertEqual(tx['corrections'][0]['before']['amount'], 10.0)
        backups = os.listdir(os.path.join(self.dir, 'backups'))
        self.assertEqual(len(backups), 1)

    def test_koreksi_deposit_memperbarui_modal(self):
        self.t.correct_transaction(0, amount=1200.0)
        self.assertAlmostEqual(self.t.net_external_capital(), 1200.0)
        self.assertAlmostEqual(self.h('USDT')['amount'], 1200.0)

    def test_dry_run_tidak_menyimpan(self):
        self.t.add_transaction('SUI', 'BUY', 10.0, 1.0)
        self.t.correct_transaction(1, amount=20.0, dry_run=True)
        self.assertEqual(self.h('SUI')['amount'], 10.0)
        self.assertEqual(self.saved()['transactions'][1]['amount'], 10.0)

    def test_koreksi_yang_membuat_riwayat_mustahil_ditolak(self):
        self.t.add_transaction('SUI', 'BUY', 10.0, 1.0)
        self.t.add_transaction('SUI', 'SELL', 8.0, 1.0)
        with self.assertRaises(ValidationError):
            self.t.correct_transaction(1, amount=5.0)        # lalu jual 8 > 5
        self.assertEqual(self.h('SUI')['amount'], 2.0)       # tidak ada yang berubah
        self.assertEqual(self.saved()['transactions'][1]['amount'], 10.0)

    def test_field_tak_dikenal_ditolak(self):
        with self.assertRaises(ValidationError):
            self.t.correct_transaction(0, total=5.0)


class TestDeleteTransaction(KoreksiTestCase):
    def test_hapus_transaksi_dobel(self):
        self.t.add_transaction('ARX', 'BUY', 100.0, 0.5)
        self.t.add_transaction('ARX', 'BUY', 100.0, 0.5)      # tercatat dua kali
        self.t.delete_transaction(2, reason='dobel')
        self.assertAlmostEqual(self.h('ARX')['amount'], 100.0)
        self.assertAlmostEqual(self.h('USDT')['amount'], 950.0)
        deleted = self.saved()['deleted_transactions']
        self.assertEqual(deleted[0]['deleted']['reason'], 'dobel')
        self.assertEqual(len(self.t.portofolio['transactions']), 2)


class TestRecordLoss(KoreksiTestCase):
    def cost_basis(self):
        return sum(h['total_cost'] for h in self.t.portofolio['holdings'].values())

    def test_rugi_usdt_tercatat_sebagai_realized(self):
        self.t.record_loss(49.0, 'selisih rekonsiliasi')
        self.assertAlmostEqual(self.h('USDT')['amount'], 951.0)
        self.assertAlmostEqual(self.t.portofolio['realized_pnl_total'], -49.0)
        self.assertAlmostEqual(self.t.net_external_capital(), 1000.0)   # rugi, bukan tarikan

    def test_persamaan_pembukuan_tetap_imbang(self):
        # cost basis = modal + realized. SELL USDT merusak ini, LOSS tidak.
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.record_loss(49.0, 'fee tak tercatat')
        self.assertAlmostEqual(self.cost_basis(),
                               self.t.net_external_capital() + self.t.portofolio['realized_pnl_total'])

    def test_rugi_coin_sebesar_cost_basis(self):
        self.t.add_transaction('ABC', 'BUY', 10.0, 3.0)
        self.t.record_loss(4.0, 'kena exploit', symbol='ABC')
        self.assertAlmostEqual(self.h('ABC')['amount'], 6.0)
        self.assertAlmostEqual(self.h('ABC')['realized_pnl'], -12.0)
        self.assertAlmostEqual(self.h('USDT')['amount'], 970.0)          # kas tidak tersentuh

    def test_rekonsiliasi_dan_replay_mengenali_loss(self):
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.record_loss(49.0, 'selisih')
        self.assertTrue(self.t.reconcile_cash()['ok'])
        self.assertEqual(self.t.reconcile_holdings(), {})
        rebuilt = self.t._replay([dict(t) for t in self.t.portofolio['transactions']])
        self.assertAlmostEqual(rebuilt['realized_pnl_total'], -49.0)

    def test_note_wajib_dan_tidak_boleh_melebihi_saldo(self):
        with self.assertRaises(ValidationError):
            self.t.record_loss(10.0, '')
        with self.assertRaises(ValidationError):
            self.t.record_loss(5000.0, 'terlalu besar')


class TestRecordProfit(KoreksiTestCase):
    def cost_basis(self):
        return sum(h['total_cost'] for h in self.t.portofolio['holdings'].values())

    def test_profit_usdt(self):
        self.t.record_profit(5.0, 'saldo lebih')
        self.assertAlmostEqual(self.h('USDT')['amount'], 1005.0)
        self.assertAlmostEqual(self.t.portofolio['realized_pnl_total'], 5.0)
        self.assertAlmostEqual(self.t.net_external_capital(), 1000.0)

    def test_profit_coin_jadi_cost_basis_dan_tidak_terhitung_dua_kali(self):
        self.t.record_profit(10.0, 'airdrop', symbol='ABC', price=2.0)
        self.assertAlmostEqual(self.h('ABC')['avg_entry'], 2.0)
        self.t.add_transaction('ABC', 'SELL', 10.0, 2.0)     # jual di harga terima
        self.assertAlmostEqual(self.t.portofolio['realized_pnl_total'], 20.0)

    def test_persamaan_pembukuan_tetap_imbang(self):
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.record_profit(7.0, 'reward')
        self.assertAlmostEqual(self.cost_basis(),
                               self.t.net_external_capital() + self.t.portofolio['realized_pnl_total'])
        self.assertTrue(self.t.reconcile_cash()['ok'])
        self.assertEqual(self.t.reconcile_holdings(), {})

    def test_coin_wajib_price(self):
        with self.assertRaises(ValidationError):
            self.t.record_profit(10.0, 'airdrop', symbol='ABC')


class TestKoreksiLossProfit(KoreksiTestCase):
    def test_loss_kebanyakan_dikoreksi_jumlahnya(self):
        # LOSS tercatat kebanyakan (80), seharusnya 50.
        self.t.record_loss(80.0, 'selisih rekonsiliasi')
        self.t.correct_transaction(1, amount=50.0)
        self.assertAlmostEqual(self.h('USDT')['amount'], 1000 - 50.0)
        self.assertAlmostEqual(self.t.portofolio['realized_pnl_total'], -50.0)
        tx = self.t.portofolio['transactions'][1]
        self.assertEqual(tx['type'], 'LOSS')
        self.assertEqual(tx['corrections'][0]['before']['amount'], 80.0)

    def test_loss_hanya_boleh_dikoreksi_amount(self):
        self.t.record_loss(10.0, 'x')
        with self.assertRaises(ValidationError):
            self.t.correct_transaction(1, price=1.0)
        with self.assertRaises(ValidationError):
            self.t.correct_transaction(1, type='SELL')


class TestReplayCocokDenganPencatatan(KoreksiTestCase):
    def test_replay_riwayat_normal_identik_dengan_holdings(self):
        self.t.add_transaction('BTC', 'BUY', 2.0, 100.0)
        self.t.add_transaction('BTC', 'SELL', 1.0, 150.0)
        self.t.add_transaction('SUI', 'BUY', 50.0, 1.0, settle_in_usdt=False)
        self.t.add_transaction('USDT', 'WITHDRAW', 100.0, 1.0)
        rebuilt = self.t._replay([dict(t) for t in self.t.portofolio['transactions']])
        self.assertEqual(rebuilt['holdings'], self.t.portofolio['holdings'])
        self.assertAlmostEqual(rebuilt['external_capital'], self.t.net_external_capital())
        self.assertAlmostEqual(rebuilt['realized_pnl_total'], self.t.portofolio['realized_pnl_total'])


if __name__ == '__main__':
    unittest.main()
