"""
Test pembukuan modal & kas: leg USDT otomatis, flag settle_in_usdt,
DEPOSIT/WITHDRAW, dan return atas modal.

Pertanyaan yang dijawab test ini: kalau setor $100, beli SUI $100, SUI naik 100%,
lalu jual - apakah sistem melaporkan untung dan return yang benar?
"""
import os
import tempfile
import unittest

from crypto_analyzer.portofolio.tracker import PortofolioTracker
from crypto_analyzer.utils.validators import ValidationError


class KasTestCase(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix='.json')
        os.close(fd)
        os.remove(self.path)
        self.t = PortofolioTracker(self.path)

    def tearDown(self):
        if os.path.exists(self.path):
            os.remove(self.path)

    def cash(self):
        return self.t.portofolio['holdings'].get('USDT', {}).get('amount', 0)

    def value(self, prices):
        self.t.fetcher.fetch_multiple_prices = lambda s: {
            f'{c}USDT': {'price': p} for c, p in prices.items()}
        return self.t.get_current_valuation()


class TestLegUsdtOtomatis(KasTestCase):
    def setUp(self):
        super().setUp()
        self.t.add_transaction('USDT', 'DEPOSIT', 100.0, 1.0)

    def test_deposit_menambah_kas(self):
        self.assertEqual(self.cash(), 100.0)

    def test_beli_coin_mengurangi_kas_sendiri(self):
        """Tidak perlu lagi mencatat 'SELL USDT' manual."""
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.assertEqual(self.cash(), 0.0)
        self.assertEqual(self.t.portofolio['holdings']['SUI']['amount'], 100.0)

    def test_jual_coin_menambah_kas(self):
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.add_transaction('SUI', 'SELL', 100.0, 2.0)
        self.assertEqual(self.cash(), 200.0)

    def test_kas_tidak_pernah_punya_pnl_sendiri(self):
        """USDT itu kas: avg_entry dipatok 1.0, tidak ada untung/rugi di situ."""
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.add_transaction('SUI', 'SELL', 100.0, 2.0)
        usdt = self.t.portofolio['holdings']['USDT']
        self.assertEqual(usdt['avg_entry'], 1.0)
        self.assertEqual(usdt['realized_pnl'], 0)


class TestGuardSaldoMinus(KasTestCase):
    """
    Kondisi yang dikhawatirkan: beli coin pakai rupiah langsung tanpa mampir ke
    USDT. Default settle_in_usdt=True akan membuat kas minus, jadi harus ditolak
    dengan pesan yang mengarahkan ke flag-nya.
    """
    def test_beli_tanpa_kas_ditolak(self):
        with self.assertRaises(ValidationError):
            self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)

    def test_pesan_error_menyebut_flagnya(self):
        try:
            self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
            self.fail('seharusnya ditolak')
        except ValidationError as e:
            self.assertIn('settle_in_usdt=False', str(e))

    def test_kas_tidak_pernah_minus(self):
        self.t.add_transaction('USDT', 'DEPOSIT', 50.0, 1.0)
        try:
            self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        except ValidationError:
            pass
        self.assertEqual(self.cash(), 50.0)

    def test_penolakan_tidak_menyentuh_posisi_coin(self):
        try:
            self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        except ValidationError:
            pass
        self.assertNotIn('SUI', self.t.portofolio['holdings'])


class TestBeliPakaiRupiah(KasTestCase):
    """settle_in_usdt=False: dana dari luar, kas tidak tersentuh."""
    def test_kas_tidak_berubah(self):
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0, settle_in_usdt=False)
        self.assertEqual(self.cash(), 0.0)
        self.assertEqual(self.t.portofolio['holdings']['SUI']['amount'], 100.0)

    def test_dihitung_sebagai_modal_eksternal(self):
        """Uangnya datang dari luar portofolio, jadi memang modal baru."""
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0, settle_in_usdt=False)
        self.assertEqual(self.t.net_external_capital(), 100.0)

    def test_jual_keluar_mengurangi_modal(self):
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0, settle_in_usdt=False)
        self.t.add_transaction('SUI', 'SELL', 100.0, 1.5, settle_in_usdt=False)
        self.assertEqual(self.t.net_external_capital(), -50.0)

    def test_swap_coin_ke_coin_tidak_mengubah_modal(self):
        """SELL A + BUY B senilai sama: modal bersih harus tetap."""
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0, settle_in_usdt=False)
        modal = self.t.net_external_capital()
        self.t.add_transaction('SUI', 'SELL', 100.0, 1.0, settle_in_usdt=False)
        self.t.add_transaction('BTC', 'BUY', 1.0, 100.0, settle_in_usdt=False)
        self.assertAlmostEqual(self.t.net_external_capital(), modal)


class TestSkenarioPengguna(KasTestCase):
    """
    Skenario yang ditanyakan: setor 100, beli SUI 100, SUI naik 100%, jual 200.
    Return atas modal harus +100%, bukan +0.00%.
    """
    def setUp(self):
        super().setUp()
        self.t.add_transaction('USDT', 'DEPOSIT', 100.0, 1.0)
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.add_transaction('SUI', 'SELL', 100.0, 2.0)

    def test_modal_tetap_seratus(self):
        self.assertEqual(self.t.net_external_capital(), 100.0)

    def test_nilai_portofolio_dua_ratus(self):
        v = self.value({})
        self.assertAlmostEqual(v['total_value'], 200.0)

    def test_return_atas_modal_seratus_persen(self):
        v = self.value({})
        self.assertAlmostEqual(v['return_on_capital_pct'], 100.0)
        self.assertAlmostEqual(v['pnl_vs_capital'], 100.0)

    def test_total_pnl_tetap_benar(self):
        v = self.value({})
        self.assertAlmostEqual(v['total_pnl_incl_realized'], 100.0)


class TestReturnAtasModal(KasTestCase):
    def test_rugi_terlaporkan_negatif(self):
        """Dulu putaran rugi juga terbaca +0.00%."""
        self.t.add_transaction('USDT', 'DEPOSIT', 100.0, 1.0)
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.add_transaction('SUI', 'SELL', 100.0, 0.6)
        v = self.value({})
        self.assertAlmostEqual(v['return_on_capital_pct'], -40.0)

    def test_dua_putaran_untung_terakumulasi(self):
        self.t.add_transaction('USDT', 'DEPOSIT', 100.0, 1.0)
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.add_transaction('SUI', 'SELL', 100.0, 2.0)
        self.t.add_transaction('BTC', 'BUY', 2.0, 100.0)
        self.t.add_transaction('BTC', 'SELL', 2.0, 150.0)
        v = self.value({})
        self.assertAlmostEqual(v['return_on_capital_pct'], 200.0)

    def test_setoran_tambahan_menaikkan_penyebut(self):
        """Setor lagi bukan keuntungan - return harus turun, bukan naik."""
        self.t.add_transaction('USDT', 'DEPOSIT', 100.0, 1.0)
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.add_transaction('SUI', 'SELL', 100.0, 2.0)
        self.t.add_transaction('USDT', 'DEPOSIT', 100.0, 1.0)
        v = self.value({})
        self.assertEqual(v['net_capital'], 200.0)
        self.assertAlmostEqual(v['return_on_capital_pct'], 50.0)   # untung 100 atas modal 200

    def test_withdraw_mengurangi_modal(self):
        self.t.add_transaction('USDT', 'DEPOSIT', 200.0, 1.0)
        self.t.add_transaction('USDT', 'WITHDRAW', 50.0, 1.0)
        self.assertEqual(self.t.net_external_capital(), 150.0)
        self.assertEqual(self.cash(), 150.0)

    def test_withdraw_tidak_merealisasi_pnl(self):
        """Menarik kas keluar bukan menjual posisi."""
        self.t.add_transaction('USDT', 'DEPOSIT', 200.0, 1.0)
        self.t.add_transaction('USDT', 'WITHDRAW', 50.0, 1.0)
        self.assertEqual(self.t.portofolio['realized_pnl_total'], 0)

    def test_modal_nol_melaporkan_none_bukan_nol(self):
        """Riwayat lama tanpa DEPOSIT: jangan sampai terbaca 'untung nol'."""
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0, settle_in_usdt=False)
        self.t.add_transaction('SUI', 'SELL', 100.0, 1.0, settle_in_usdt=False)
        v = self.value({})
        self.assertEqual(v['net_capital'], 0)
        self.assertIsNone(v['return_on_capital_pct'])

    def test_baseline_manual_mengaktifkan_return(self):
        # Pola era lama: kas masuk lewat 'BUY USDT' manual, tidak tercatat sebagai modal.
        # add_transaction kini menolak bentuk ini, jadi barisnya disuntikkan
        # langsung seperti saat dimuat dari file riwayat lama.
        lama = {'timestamp': '2026-01-01T00:00:00', 'symbol': 'USDT', 'type': 'BUY',
                'amount': 100.0, 'price': 1.0, 'total': 100.0}
        self.t._apply_transaction(self.t.portofolio, lama)
        self.t.portofolio['transactions'].append(lama)
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.set_capital_baseline(80.0, 'modal riwayat lama')
        v = self.value({'SUI': 1.0})
        self.assertEqual(v['net_capital'], 80.0)
        self.assertAlmostEqual(v['return_on_capital_pct'], 25.0)   # nilai 100 atas modal 80

    def test_baseline_tidak_menghapus_deposit_yang_sudah_tercatat(self):
        self.t.add_transaction('USDT', 'DEPOSIT', 30.0, 1.0)
        self.t.set_capital_baseline(1000.0, 'era lama')
        self.assertEqual(self.t.net_external_capital(), 1030.0)
        # Koreksi baseline tidak menghitung deposit dua kali.
        self.t.set_capital_baseline(900.0, 'koreksi')
        self.assertEqual(self.t.net_external_capital(), 930.0)


class TestRekonsiliasiKas(KasTestCase):
    def test_kas_cocok_setelah_trade_normal(self):
        self.t.add_transaction('USDT', 'DEPOSIT', 100.0, 1.0)
        self.t.add_transaction('SUI', 'BUY', 40.0, 1.0)
        self.t.add_transaction('SUI', 'SELL', 40.0, 1.5)
        r = self.t.reconcile_cash()
        self.assertTrue(r['ok'], f"selisih {r['difference']}")
        self.assertAlmostEqual(r['actual'], 120.0)

    def test_trade_luar_tidak_menggeser_rekonsiliasi(self):
        self.t.add_transaction('USDT', 'DEPOSIT', 100.0, 1.0)
        self.t.add_transaction('SUI', 'BUY', 50.0, 1.0, settle_in_usdt=False)
        r = self.t.reconcile_cash()
        self.assertTrue(r['ok'], f"selisih {r['difference']}")
        self.assertAlmostEqual(r['actual'], 100.0)

    def test_ketidakcocokan_terdeteksi(self):
        self.t.add_transaction('USDT', 'DEPOSIT', 100.0, 1.0)
        # rusakkan saldo seperti kalau ada leg yang hilang
        self.t.portofolio['holdings']['USDT']['amount'] = 60.0
        r = self.t.reconcile_cash()
        self.assertFalse(r['ok'])
        self.assertAlmostEqual(r['difference'], -40.0)


class TestRekonsiliasiHoldings(KasTestCase):
    def setUp(self):
        super().setUp()
        self.t.add_transaction('USDT', 'DEPOSIT', 1000.0, 1.0)

    def test_holdings_cocok_setelah_trade_normal(self):
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.add_transaction('SUI', 'SELL', 40.0, 1.5)
        self.assertEqual(self.t.reconcile_holdings(), {})

    def test_holdings_diedit_manual_terdeteksi(self):
        """Kasus nyata: holding pernah diperbaiki tangan, riwayat tidak ikut."""
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.portofolio['holdings']['SUI']['amount'] = 64.93
        m = self.t.reconcile_holdings()
        self.assertIn('SUI', m)
        self.assertAlmostEqual(m['SUI']['rebuilt'], 100.0)
        self.assertAlmostEqual(m['SUI']['stored'], 64.93)

    def test_transaksi_hilang_terdeteksi(self):
        """Kasus nyata ARX: satu SELL tidak pernah tercatat."""
        self.t.add_transaction('SUI', 'BUY', 286.77, 0.1337)
        # SELL-nya benar-benar terjadi (saldo turun) tapi tidak pernah dicatat
        self.t.portofolio['holdings']['SUI']['amount'] = 0.30
        m = self.t.reconcile_holdings()
        self.assertIn('SUI', m)
        self.assertLess(m['SUI']['stored'], m['SUI']['rebuilt'])

    def test_leg_usdt_otomatis_ikut_direkonstruksi(self):
        """Kas tidak punya baris transaksi sendiri - harus tetap terhitung."""
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)
        self.t.add_transaction('BTC', 'BUY', 1.0, 200.0)
        m = self.t.reconcile_holdings()
        self.assertNotIn('USDT', m)


if __name__ == '__main__':
    unittest.main()
