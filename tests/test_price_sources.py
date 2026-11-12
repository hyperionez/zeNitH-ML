"""
Test rantai sumber harga: USDT -> CoinGecko PREFERRED -> Binance -> CoinGecko
cadangan -> DexScreener, dan pelaporan coin yang gagal.

Semua panggilan jaringan diganti stub, jadi test ini deterministik dan jalan
tanpa internet.
"""
import os
import tempfile
import unittest

from crypto_analyzer.config.settings import Config
from crypto_analyzer.portofolio.tracker import PortofolioTracker


class RantaiHargaTestCase(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix='.json')
        os.close(fd)
        os.remove(self.path)
        self.t = PortofolioTracker(self.path)

        # BTC: ada di Binance      LIT: PREFERRED (Binance punya coin lain)
        # GHOST: tidak ada di mana pun   DEXONLY: hanya punya pool DEX
        self.t.add_transaction('USDT', 'DEPOSIT', 450.0, 1.0)
        for coin in ('BTC', 'LIT', 'GHOST', 'DEXONLY'):
            self.t.add_transaction(coin, 'BUY', 1.0, 100.0)   # sisa kas $50

        self.cg_calls = []
        self.dex_calls = []
        self.t._fetch_coingecko_prices = self._fake_cg
        self.t._fetch_dexscreener_price = self._fake_dex

        self._ids = dict(Config.COINGECKO_IDS)
        self._pref = set(Config.COINGECKO_PREFERRED)
        self._dex = dict(Config.DEX_OVERRIDES)
        Config.COINGECKO_IDS.update({'BTC': 'bitcoin', 'LIT': 'lighter'})
        Config.COINGECKO_PREFERRED.add('LIT')
        Config.DEX_OVERRIDES['DEXONLY'] = '0xabc'

    def tearDown(self):
        Config.COINGECKO_IDS.clear(); Config.COINGECKO_IDS.update(self._ids)
        Config.COINGECKO_PREFERRED.clear(); Config.COINGECKO_PREFERRED.update(self._pref)
        Config.DEX_OVERRIDES.clear(); Config.DEX_OVERRIDES.update(self._dex)
        if os.path.exists(self.path):
            os.remove(self.path)

    def _fake_cg(self, ids):
        self.cg_calls.append(list(ids))
        return {'bitcoin': 84000.0, 'lighter': 4.70}

    def _fake_dex(self, coin):
        self.dex_calls.append(coin)
        return 0.42 if coin == 'DEXONLY' else None


class TestUrutanSumber(RantaiHargaTestCase):
    def test_usdt_selalu_satu_dolar(self):
        prices, _ = self.t._resolve_prices({})
        self.assertEqual(prices['USDT'], 1.0)

    def test_binance_dipakai_untuk_coin_biasa(self):
        prices, _ = self.t._resolve_prices({'BTCUSDT': {'price': 85000.0}})
        self.assertEqual(prices['BTC'], 85000.0)

    def test_preferred_menang_atas_binance(self):
        """LITUSDT di Binance itu Litentry, bukan Lighter yang dipegang."""
        prices, _ = self.t._resolve_prices({'LITUSDT': {'price': 0.147}})
        self.assertEqual(prices['LIT'], 4.70)

    def test_dexscreener_dipakai_paling_akhir(self):
        prices, _ = self.t._resolve_prices({})
        self.assertEqual(prices['DEXONLY'], 0.42)
        self.assertIn('DEXONLY', self.dex_calls)

    def test_coingecko_dipanggil_sekali_saja(self):
        """Regresi: satu request per coin bikin free tier kena HTTP 429."""
        self.t._resolve_prices({})
        self.assertEqual(len(self.cg_calls), 1)


class TestCadanganSaatBinanceMati(RantaiHargaTestCase):
    """
    Inti perbaikan: Binance diblokir ISP tidak boleh menghapus seluruh valuasi.
    BTC harus tetap dapat harga dari CoinGecko walaupun bukan PREFERRED.
    """
    def test_coin_binance_jatuh_ke_coingecko(self):
        prices, missing = self.t._resolve_prices(None)
        self.assertEqual(prices['BTC'], 84000.0)
        self.assertNotIn('BTC', missing)

    def test_binance_tetap_diutamakan_saat_sehat(self):
        prices, _ = self.t._resolve_prices({'BTCUSDT': {'price': 85000.0}})
        self.assertEqual(prices['BTC'], 85000.0)   # bukan 84000 dari CoinGecko

    def test_coingecko_tidak_dipanggil_kalau_binance_cukup(self):
        """Hemat kuota: cadangan hanya dipakai kalau memang ada yang kurang."""
        self.t.add_transaction('GHOST', 'SELL', 1.0, 100.0)
        self.t.add_transaction('DEXONLY', 'SELL', 1.0, 100.0)
        self.t._resolve_prices({'BTCUSDT': {'price': 85000.0}})
        # hanya id PREFERRED (lighter) yang diminta, bukan bitcoin
        self.assertEqual(self.cg_calls, [['lighter']])


class TestPelaporanCoinGagal(RantaiHargaTestCase):
    def test_coin_tanpa_sumber_masuk_daftar_missing(self):
        prices, missing = self.t._resolve_prices({})
        self.assertNotIn('GHOST', prices)
        self.assertIn('GHOST', missing)

    def test_valuation_membawa_missing_prices(self):
        self.t.fetcher.fetch_multiple_prices = lambda syms: {}
        v = self.t.get_current_valuation()
        self.assertIn('GHOST', v['missing_prices'])

    def test_missing_kosong_kalau_semua_dapat_harga(self):
        self.t.add_transaction('GHOST', 'SELL', 1.0, 100.0)
        self.t.fetcher.fetch_multiple_prices = lambda syms: {'BTCUSDT': {'price': 85000.0}}
        v = self.t.get_current_valuation()
        self.assertEqual(v['missing_prices'], [])

    def test_summary_memperingatkan_saat_tidak_lengkap(self):
        """
        Total yang kehilangan posisi tidak boleh tampil seperti total penuh -
        inilah yang bikin total parsial terbaca meyakinkan saat banyak coin hilang.
        """
        import contextlib, io as _io
        self.t.fetcher.fetch_multiple_prices = lambda syms: {}
        v = self.t.get_current_valuation()
        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.t.display_summary(v)
        out = buf.getvalue()
        self.assertIn('VALUASI TIDAK LENGKAP', out)
        self.assertIn('GHOST', out)
        self.assertIn('SEBAGIAN', out)

    def test_summary_bersih_kalau_lengkap(self):
        self.t.add_transaction('GHOST', 'SELL', 1.0, 100.0)
        self.t.fetcher.fetch_multiple_prices = lambda syms: {'BTCUSDT': {'price': 85000.0}}
        import contextlib, io as _io
        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.t.display_summary(self.t.get_current_valuation())
        out = buf.getvalue()
        self.assertNotIn('TIDAK LENGKAP', out)
        self.assertNotIn('SEBAGIAN', out)


class TestPetaCoinGeckoLengkap(unittest.TestCase):
    """
    Tiap coin yang dipegang harus punya id CoinGecko eksplisit, supaya kalau
    Binance mati tidak ada posisi yang kehilangan harga. Id tidak boleh ditebak
    dari ticker: satu ticker bisa cocok dengan banyak coin.
    """
    def test_semua_preferred_punya_id(self):
        for coin in Config.COINGECKO_PREFERRED:
            self.assertIn(coin, Config.COINGECKO_IDS,
                          f'{coin} ada di PREFERRED tapi tidak punya id CoinGecko')

    def test_tidak_ada_id_duplikat(self):
        ids = list(Config.COINGECKO_IDS.values())
        self.assertEqual(len(ids), len(set(ids)),
                         'ada dua ticker menunjuk id CoinGecko yang sama')


if __name__ == '__main__':
    unittest.main()
