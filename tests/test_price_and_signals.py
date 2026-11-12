"""
Test indikator teknikal dan backtest. Rantai sumber harga diuji terpisah di
test_price_sources.py.
"""
import os
import tempfile
import unittest

import pandas as pd

from crypto_analyzer.analysis.backtest import _signal_for_row, run_backtest
from crypto_analyzer.analysis.indicators import TechnicalIndicators


class TestRSI(unittest.TestCase):
    def test_harga_naik_terus_memberi_rsi_100(self):
        naik = pd.Series(range(1, 60), dtype=float)
        self.assertAlmostEqual(TechnicalIndicators.calculate_rsi(naik).iloc[-1], 100.0)

    def test_harga_turun_terus_mendekati_rsi_nol(self):
        turun = pd.Series(range(60, 1, -1), dtype=float)
        self.assertLess(TechnicalIndicators.calculate_rsi(turun).iloc[-1], 1.0)

    def test_memakai_smoothing_wilder(self):
        """Nilainya harus sama dengan EMA alpha=1/period, bukan rolling mean."""
        harga = pd.Series([44, 44.3, 44.1, 43.6, 44.3, 44.8, 45.1, 45.4, 45.1,
                           45.8, 46.1, 45.9, 46.0, 46.0, 46.4, 46.2, 45.6, 46.3,
                           46.5, 46.2, 46.0, 46.0, 46.4], dtype=float)
        d = harga.diff()
        g, l = d.clip(lower=0), -d.clip(upper=0)
        wilder = 100 - 100 / (1 + g.ewm(alpha=1/14, adjust=False).mean()
                                / l.ewm(alpha=1/14, adjust=False).mean())
        hasil = TechnicalIndicators.calculate_rsi(harga)
        self.assertAlmostEqual(hasil.iloc[-1], wilder.iloc[-1], places=6)

    def test_rsi_selalu_di_rentang_nol_seratus(self):
        harga = pd.Series([10, 12, 11, 15, 14, 18, 17, 20, 19, 25, 22, 30,
                           28, 26, 31, 29, 35, 33, 40, 38], dtype=float)
        rsi = TechnicalIndicators.calculate_rsi(harga).dropna()
        self.assertTrue((rsi >= 0).all() and (rsi <= 100).all())


class TestBacktestTanpaLookahead(unittest.TestCase):
    def setUp(self):
        import numpy as np
        n = 260
        harga = 100 + np.cumsum(np.sin(np.arange(n) / 9) * 2)
        self.df = pd.DataFrame({
            'timestamp': pd.date_range('2025-01-01', periods=n, freq='D'),
            'open': harga, 'high': harga * 1.01, 'low': harga * 0.99,
            'close': harga, 'volume': 1000.0,
        })
        fd, self.path = tempfile.mkstemp(suffix='.csv')
        os.close(fd)
        self.df.to_csv(self.path, index=False)

    def tearDown(self):
        if os.path.exists(self.path):
            os.remove(self.path)

    def test_sinyal_digeser_satu_bar(self):
        """
        Sinyal bar t harus dieksekusi di bar t+1. Kalau eksekusi terjadi di bar
        yang sama, backtest memakai harga close yang belum terlihat saat itu.
        """
        import numpy as np
        df = pd.read_csv(self.path, parse_dates=['timestamp']).set_index('timestamp')
        ind = TechnicalIndicators()
        df['sma_20'] = ind.calculate_sma(df['close'], 20)
        df['rsi'] = ind.calculate_rsi(df['close'])
        df['macd'], df['macd_signal'], _ = ind.calculate_macd(df['close'])
        mentah = df.apply(_signal_for_row, axis=1)

        hasil = run_backtest(self.path)
        for trade in hasil['trades']:
            posisi = df.index.get_loc(trade['date'])
            self.assertGreater(posisi, 0)
            # sinyal yang memicu trade ini ada di bar SEBELUMNYA
            self.assertEqual(mentah.iloc[posisi - 1], trade['type'])

    def test_ekuitas_tidak_pernah_negatif(self):
        hasil = run_backtest(self.path)
        self.assertTrue((hasil['equity_curve'] > 0).all())

    def test_fee_mengurangi_hasil(self):
        tanpa_fee = run_backtest(self.path, fee_pct=0.0)['strategy_return_pct']
        dengan_fee = run_backtest(self.path, fee_pct=0.01)['strategy_return_pct']
        self.assertLess(dengan_fee, tanpa_fee)


if __name__ == '__main__':
    unittest.main()
