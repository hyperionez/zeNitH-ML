"""
Test aritmetika portofolio - bagian yang memegang uang dan menulis permanen ke
portofolio.json. Semuanya memakai file sementara dan tidak menyentuh jaringan,
jadi aman dijalankan kapan saja:

    python -m unittest discover tests
"""
import json
import os
import tempfile
import unittest

from crypto_analyzer.portofolio.tracker import PortofolioTracker
from crypto_analyzer.utils.validators import ValidationError, validate_transaction


class PortofolioTestCase(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix='.json')
        os.close(fd)
        os.remove(self.path)          # biar tracker mulai dari portofolio kosong
        self.t = PortofolioTracker(self.path)
        # Sediakan kas lewat DEPOSIT: sejak leg USDT diturunkan otomatis, BUY coin
        # butuh saldo USDT yang cukup (atau settle_in_usdt=False kalau dari luar).
        self.t.add_transaction('USDT', 'DEPOSIT', 10000.0, 1.0)

    def tearDown(self):
        if os.path.exists(self.path):
            os.remove(self.path)

    def holding(self, coin):
        return self.t.portofolio['holdings'][coin]


class TestBuyMath(PortofolioTestCase):
    def test_buy_pertama_menetapkan_avg_entry(self):
        self.t.add_transaction('BTC', 'BUY', 2.0, 100.0)
        h = self.holding('BTC')
        self.assertEqual(h['amount'], 2.0)
        self.assertEqual(h['total_cost'], 200.0)
        self.assertEqual(h['avg_entry'], 100.0)

    def test_buy_kedua_merata_ratakan_harga(self):
        self.t.add_transaction('BTC', 'BUY', 1.0, 100.0)
        self.t.add_transaction('BTC', 'BUY', 1.0, 200.0)
        h = self.holding('BTC')
        self.assertEqual(h['amount'], 2.0)
        self.assertEqual(h['total_cost'], 300.0)
        self.assertEqual(h['avg_entry'], 150.0)


class TestSellMath(PortofolioTestCase):
    def setUp(self):
        super().setUp()
        self.t.add_transaction('BTC', 'BUY', 10.0, 100.0)   # avg entry 100

    def test_sell_sebagian_menghitung_realized_pnl(self):
        self.t.add_transaction('BTC', 'SELL', 4.0, 150.0)   # untung 50/unit
        h = self.holding('BTC')
        self.assertAlmostEqual(h['realized_pnl'], 200.0)
        self.assertAlmostEqual(self.t.portofolio['realized_pnl_total'], 200.0)
        self.assertAlmostEqual(h['amount'], 6.0)
        self.assertAlmostEqual(h['avg_entry'], 100.0)       # avg entry tidak berubah
        self.assertAlmostEqual(h['total_cost'], 600.0)      # cost basis ikut sisa posisi

    def test_sell_rugi_menghasilkan_realized_negatif(self):
        self.t.add_transaction('BTC', 'SELL', 5.0, 80.0)
        self.assertAlmostEqual(self.holding('BTC')['realized_pnl'], -100.0)

    def test_jual_habis_menolkan_posisi(self):
        self.t.add_transaction('BTC', 'SELL', 10.0, 120.0)
        h = self.holding('BTC')
        self.assertEqual(h['amount'], 0)
        self.assertEqual(h['total_cost'], 0)
        self.assertEqual(h['avg_entry'], 0)

    def test_jual_habis_tidak_menyisakan_debu_float(self):
        """Regresi: sisa seperti -1e-08 pernah muncul sebagai alokasi negatif."""
        self.t.add_transaction('ETH', 'BUY', 0.1, 1000.0)
        self.t.add_transaction('ETH', 'SELL', 0.1, 1000.0)
        self.assertEqual(self.holding('ETH')['amount'], 0)


class TestOversellDitolak(PortofolioTestCase):
    """
    Regresi untuk bug terparah: SELL melebihi saldo menghasilkan holding negatif
    DAN realized PnL palsu yang ditulis permanen ke portofolio.json.
    """
    def setUp(self):
        super().setUp()
        self.t.add_transaction('BTC', 'BUY', 1.0, 100.0)

    def test_jual_lebih_dari_saldo_ditolak(self):
        with self.assertRaises(ValidationError):
            self.t.add_transaction('BTC', 'SELL', 999.0, 100.0)

    def test_saldo_tidak_berubah_setelah_penolakan(self):
        try:
            self.t.add_transaction('BTC', 'SELL', 999.0, 100.0)
        except ValidationError:
            pass
        h = self.holding('BTC')
        self.assertEqual(h['amount'], 1.0)
        self.assertEqual(h['realized_pnl'], 0)
        self.assertEqual(self.t.portofolio['realized_pnl_total'], 0)

    def test_penolakan_tidak_mencemari_file_di_disk(self):
        try:
            self.t.add_transaction('BTC', 'SELL', 999.0, 100.0)
        except ValidationError:
            pass
        with open(self.path) as f:
            saved = json.load(f)
        self.assertEqual(saved['holdings']['BTC']['amount'], 1.0)
        self.assertEqual(saved['realized_pnl_total'], 0)

    def test_jual_coin_yang_tidak_dipegang_ditolak(self):
        with self.assertRaises(ValidationError):
            self.t.add_transaction('DOGE', 'SELL', 1.0, 100.0)


class TestValidasiInput(unittest.TestCase):
    def test_tipe_transaksi_harus_buy_atau_sell(self):
        with self.assertRaises(ValidationError):
            validate_transaction('BTC', 'HOLD', 1.0, 100.0)

    def test_jumlah_negatif_ditolak(self):
        with self.assertRaises(ValidationError):
            validate_transaction('BTC', 'BUY', -1.0, 100.0)

    def test_harga_nol_ditolak(self):
        with self.assertRaises(ValidationError):
            validate_transaction('BTC', 'BUY', 1.0, 0)

    def test_input_valid_lolos(self):
        self.assertTrue(validate_transaction('BTC', 'BUY', 1.0, 100.0))


if __name__ == '__main__':
    unittest.main()
