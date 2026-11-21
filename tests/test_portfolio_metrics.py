"""
Test alokasi atas modal dan metrik risiko portofolio. Harga disuntikkan
langsung, jadi tidak ada panggilan jaringan:

    python -m unittest tests.test_portfolio_metrics
"""
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from crypto_analyzer.analysis import portfolio_metrics as pm
from crypto_analyzer.portofolio.tracker import PortofolioTracker


class TestCostAllocation(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix='.json')
        os.close(fd)
        os.remove(self.path)
        self.t = PortofolioTracker(self.path)
        self.t.add_transaction('USDT', 'DEPOSIT', 1000.0, 1.0)
        self.t.add_transaction('BTC', 'BUY', 3.0, 100.0)    # modal $300
        self.t.add_transaction('SUI', 'BUY', 100.0, 1.0)    # modal $100, sisa kas $600

    def tearDown(self):
        if os.path.exists(self.path):
            os.remove(self.path)

    def valuation(self, prices):
        with patch.object(self.t.fetcher, 'fetch_multiple_prices', return_value={}), \
             patch.object(self.t, '_resolve_prices', return_value=(prices, [])):
            return self.t.get_current_valuation()

    def test_alokasi_modal_tidak_ikut_bergeser_karena_pnl(self):
        # BTC naik 3x: alokasi nilai melonjak, alokasi modal tetap 30%.
        v = self.valuation({'USDT': 1.0, 'BTC': 300.0, 'SUI': 1.0})
        pos = {p['coin']: p for p in v['position']}
        self.assertAlmostEqual(pos['BTC']['cost_allocation_pct'], 30.0)
        self.assertAlmostEqual(pos['SUI']['cost_allocation_pct'], 10.0)
        self.assertAlmostEqual(pos['USDT']['cost_allocation_pct'], 60.0)
        self.assertAlmostEqual(pos['BTC']['allocation_pct'], 900 / 1600 * 100)
        self.assertAlmostEqual(pos['BTC']['allocation_drift_pct'],
                               pos['BTC']['allocation_pct'] - 30.0)

    def test_alokasi_modal_berjumlah_100(self):
        v = self.valuation({'USDT': 1.0, 'BTC': 50.0, 'SUI': 2.0})
        self.assertAlmostEqual(sum(p['cost_allocation_pct'] for p in v['position']), 100.0)


class TestRiskMath(unittest.TestCase):
    def test_sharpe_dan_volatilitas_sesuai_rumus(self):
        rng = np.random.default_rng(0)
        r = pd.Series(rng.normal(0.002, 0.03, 300))
        m = pm.risk_metrics(r, risk_free_rate=0.0)
        self.assertAlmostEqual(m['ann_volatility'], r.std() * np.sqrt(365))
        self.assertAlmostEqual(m['sharpe'], r.mean() / r.std() * np.sqrt(365))

    def test_max_drawdown_dari_puncak(self):
        # 1.0 -> 1.1 -> 0.55 -> 0.605 : drawdown terdalam -50%
        r = pd.Series([0.10, -0.50, 0.10])
        self.assertAlmostEqual(pm.risk_metrics(r)['max_drawdown'], -0.5)

    def test_beta_dua_kali_benchmark(self):
        rng = np.random.default_rng(1)
        b = pd.Series(rng.normal(0, 0.02, 200))
        m = pm.risk_metrics(2 * b, b)
        self.assertAlmostEqual(m['beta'], 2.0)
        self.assertAlmostEqual(m['correlation'], 1.0)

    def test_var_dan_cvar_historis(self):
        r = pd.Series(np.linspace(-0.10, 0.09, 20))    # 20 hari, terburuk -10%
        m = pm.risk_metrics(r)
        self.assertGreater(m['cvar_95'], 0)
        self.assertGreaterEqual(m['cvar_95'], m['var_95'])

    def test_kontribusi_risiko_berjumlah_1_dan_kas_nol(self):
        rng = np.random.default_rng(2)
        R = pd.DataFrame({'A': rng.normal(0, 0.05, 250),
                          'B': rng.normal(0, 0.01, 250),
                          'USDT': 0.0})
        w = pd.Series({'A': 0.2, 'B': 0.5, 'USDT': 0.3})
        rc = pm.risk_contributions(R, w)
        self.assertAlmostEqual(rc.sum(), 1.0)
        self.assertEqual(rc['USDT'], 0.0)
        # A cuma 20% bobot tapi volatilitasnya 5x B -> mendominasi risiko.
        self.assertGreater(rc['A'], rc['B'])

    def test_varians_portofolio_nyaris_nol_dianggap_nol(self):
        R = pd.DataFrame({'A': [0.02, -0.04], 'B': [0.02, 0.16]})
        w = pd.Series({'A': 0.7, 'B': 0.3})
        self.assertGreater(float(w @ R.cov() @ w), 0)
        self.assertEqual(pm.risk_contributions(R, w).tolist(), [0.0, 0.0])
        self.assertTrue(np.isnan(pm.diversification_ratio(R, w)))

    def test_konsentrasi(self):
        c = pm.concentration(pd.Series({'A': 0.5, 'B': 0.5}))
        self.assertAlmostEqual(c['hhi'], 0.5)
        self.assertAlmostEqual(c['effective_positions'], 2.0)

    def test_concentration_normalizes_positive_weights_and_ignores_the_rest(self):
        cases = {
            'single above one': ([2.0], 1.0, 1.0),
            'three to one': ([3.0, 1.0], 0.625, 0.75),
            'equal below one': ([0.2, 0.2], 0.5, 0.5),
            'short ignored': ([3.0, 1.0, -2.0, 0.0], 0.625, 0.75),
        }
        for name, (weights, hhi, largest) in cases.items():
            with self.subTest(name):
                c = pm.concentration(pd.Series(weights, dtype=float))
                self.assertAlmostEqual(c['hhi'], hhi)
                self.assertAlmostEqual(c['effective_positions'], 1 / hhi)
                self.assertAlmostEqual(c['largest_weight'], largest)

    def test_concentration_without_positive_weight_is_zero(self):
        for weights in ([], [0.0, 0.0], [-0.5, -0.5]):
            with self.subTest(weights=weights):
                c = pm.concentration(pd.Series(weights, dtype=float))
                self.assertEqual((c['hhi'], c['effective_positions'], c['largest_weight']), (0, 0, 0))


class TestAnalyzePortfolio(unittest.TestCase):
    def test_coin_tanpa_history_dikeluarkan_dan_bobot_dinormalisasi(self):
        rng = np.random.default_rng(3)
        idx = pd.date_range('2026-01-01', periods=120, freq='D')
        closes = pd.DataFrame({
            'BTC': 100 * np.cumprod(1 + rng.normal(0, 0.02, 120)),
            'SUI': np.cumprod(1 + rng.normal(0, 0.04, 120)),
        }, index=idx)
        closes['NEW'] = np.nan
        closes.loc[idx[-10:], 'NEW'] = 1.0                 # baru listing 10 hari

        valuation = {'total_value': 1000.0, 'position': [
            {'coin': 'BTC', 'position_value': 500.0, 'allocation_pct': 50.0, 'cost_allocation_pct': 40.0},
            {'coin': 'SUI', 'position_value': 200.0, 'allocation_pct': 20.0, 'cost_allocation_pct': 30.0},
            {'coin': 'NEW', 'position_value': 100.0, 'allocation_pct': 10.0, 'cost_allocation_pct': 10.0},
            {'coin': 'USDT', 'position_value': 200.0, 'allocation_pct': 20.0, 'cost_allocation_pct': 20.0},
        ]}

        rep = pm.analyze_portfolio(PortofolioTracker.__new__(PortofolioTracker),
                                   valuation, closes=closes)
        self.assertEqual(rep['excluded'], ['NEW'])
        self.assertAlmostEqual(rep['coverage'], 0.9)
        self.assertAlmostEqual(sum(a['risk_contribution_pct'] for a in rep['per_asset']), 100.0)
        self.assertEqual(rep['portfolio']['days'], 119)
        self.assertIn('RISK & PERFORMANCE', pm.format_risk_report(rep))


if __name__ == '__main__':
    unittest.main()
