"""
Invariant pembukuan, diuji atas banyak riwayat transaksi ACAK (property test).

Test lain memeriksa persamaan pembukuan di skenario tulisan tangan. Di sini
urutan transaksinya dibuat generator dengan seed tetap, dan invariant dicek
setelah SETIAP langkah:

    1. Cost basis = Modal disetor + Realized PnL
    2. Nilai      = Cost basis + Unrealized PnL
       (gabungan 1+2: Nilai - Modal = Realized + Unrealized)
    3. Replay riwayat deterministik dan identik dengan state yang tersimpan

Semua angka karangan. Tidak menyentuh jaringan maupun data asli.
"""
import copy
import os
import random
import tempfile
import unittest

from crypto_analyzer.portofolio.tracker import PortofolioTracker
from crypto_analyzer.utils.validators import ValidationError

COINS = ('AAA', 'BBB', 'CCC')
SEEDS = range(40)
STEPS = 60
# Float, bukan Decimal: galat pembulatan menumpuk sepanjang riwayat. Port Rust
# (Decimal) harus memenuhi persamaan yang sama secara eksak.
TOL = 1e-6


def random_step(t, rng):
    """Terapkan satu transaksi acak yang sah menurut state saat ini."""
    h = t.portofolio['holdings']
    cash = h.get('USDT', {}).get('amount', 0)
    coin = rng.choice(COINS)
    held = h.get(coin, {}).get('amount', 0)
    price = round(rng.uniform(0.5, 200), 4)
    part = rng.uniform(0.1, 1.0)
    op = rng.choice(('deposit', 'withdraw', 'buy', 'buy', 'sell', 'sell_all',
                     'buy_luar', 'sell_luar', 'loss_kas', 'loss_coin',
                     'profit_kas', 'profit_coin'))

    if op == 'deposit':
        t.add_transaction('USDT', 'DEPOSIT', round(rng.uniform(1, 500), 2), 1.0)
    elif op == 'withdraw' and cash > 1:
        t.add_transaction('USDT', 'WITHDRAW', cash * part, 1.0)
    elif op == 'buy' and cash > 1:
        t.add_transaction(coin, 'BUY', cash * part * 0.5 / price, price)
    elif op == 'sell' and held > 1e-6:
        t.add_transaction(coin, 'SELL', held * part, price)
    elif op == 'sell_all' and held > 1e-6:
        t.add_transaction(coin, 'SELL', held, price)
    elif op == 'buy_luar':
        t.add_transaction(coin, 'BUY', round(rng.uniform(0.01, 5), 6), price,
                          settle_in_usdt=False)
    elif op == 'sell_luar' and held > 1e-6:
        t.add_transaction(coin, 'SELL', held * part, price, settle_in_usdt=False)
    elif op == 'loss_kas' and cash > 1:
        t.record_loss(cash * part * 0.1, 'uji')
    elif op == 'loss_coin' and held > 1e-6:
        t.record_loss(held * part, 'uji', symbol=coin)
    elif op == 'profit_kas':
        t.record_profit(round(rng.uniform(0.01, 20), 2), 'uji')
    elif op == 'profit_coin':
        t.record_profit(round(rng.uniform(0.01, 5), 6), 'uji', symbol=coin, price=price)
    # op yang tidak mungkin di state ini (mis. jual tanpa posisi) dilewati.


class TestInvariantPembukuan(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix='.json')
        os.close(fd)
        os.remove(self.path)

    def tearDown(self):
        if os.path.exists(self.path):
            os.remove(self.path)

    def new_tracker(self):
        if os.path.exists(self.path):
            os.remove(self.path)
        return PortofolioTracker(self.path)

    def assert_buku_imbang(self, t):
        p = t.portofolio
        cost_basis = sum(h['total_cost'] for h in p['holdings'].values())
        self.assertAlmostEqual(cost_basis,
                               p['external_capital'] + p['realized_pnl_total'],
                               delta=TOL)
        for sym, h in p['holdings'].items():
            self.assertGreaterEqual(h['amount'], 0, f'{sym} minus')

    def assert_nilai_imbang(self, t, rng):
        prices = {c: round(rng.uniform(0.5, 200), 4) for c in COINS}
        t.fetcher.fetch_multiple_prices = lambda s: {
            f'{c}USDT': {'price': px} for c, px in prices.items()}
        v = t.get_current_valuation()
        self.assertEqual(v['missing_prices'], [])
        for pos in v['position']:
            self.assertAlmostEqual(pos['position_value'],
                                   pos['cost_basis'] + pos['pnl_amount'], delta=TOL)
        self.assertAlmostEqual(v['total_value'], v['total_cost'] + v['total_pnl'], delta=TOL)
        # Gabungan dua persamaan: untung atas modal = realized + unrealized.
        self.assertAlmostEqual(v['total_value'] - t.net_external_capital(),
                               v['total_pnl_incl_realized'], delta=TOL)

    def test_persamaan_pembukuan_di_riwayat_acak(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                t = self.new_tracker()
                t.add_transaction('USDT', 'DEPOSIT', 1000.0, 1.0)
                for _ in range(STEPS):
                    random_step(t, rng)
                    self.assert_buku_imbang(t)
                self.assert_nilai_imbang(t, rng)

    def test_replay_deterministik_dan_identik_dengan_state(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                t = self.new_tracker()
                t.add_transaction('USDT', 'DEPOSIT', 1000.0, 1.0)
                for _ in range(STEPS):
                    random_step(t, rng)

                txs = t.portofolio['transactions']
                a = t._replay(copy.deepcopy(txs))
                b = t._replay(copy.deepcopy(txs))
                self.assertEqual(a, b)      # deterministik: sama persis, bit demi bit

                # Membangun ulang dari riwayat = mencatat satu per satu.
                self.assertEqual(a['holdings'], t.portofolio['holdings'])
                self.assertEqual(a['realized_pnl_total'], t.portofolio['realized_pnl_total'])
                self.assertEqual(a['external_capital'], t.portofolio['external_capital'])

    # ------------------------------------------------------------------ #
    #  Celah yang diketahui: transaksi yang diterima add_transaction tapi
    #  membuat persamaan 1 tidak imbang. Sengaja tidak ada di random_step.
    #  expectedFailure = "belum diperbaiki"; begitu diperbaiki (ditolak
    #  validasi ATAU dibuat imbang) test ini berubah jadi gagal dan
    #  tandanya harus dicabut.
    # ------------------------------------------------------------------ #
    def assert_imbang_atau_ditolak(self, symbol, transaction_type, amount, price):
        t = self.new_tracker()
        t.add_transaction('USDT', 'DEPOSIT', 1000.0, 1.0)
        t.add_transaction('AAA', 'BUY', 10.0, 10.0)
        try:
            t.add_transaction(symbol, transaction_type, amount, price)
        except ValidationError:
            return
        self.assert_buku_imbang(t)

    @unittest.expectedFailure
    def test_celah_withdraw_coin_di_harga_bukan_avg(self):
        # Modal turun sebesar harga pasar, cost basis turun sebesar avg_entry.
        self.assert_imbang_atau_ditolak('AAA', 'WITHDRAW', 5.0, 20.0)

    @unittest.expectedFailure
    def test_celah_buy_usdt_gaya_lama(self):
        # Kas bertambah tanpa tercatat sebagai modal maupun untung.
        self.assert_imbang_atau_ditolak('USDT', 'BUY', 100.0, 1.0)

    @unittest.expectedFailure
    def test_celah_sell_usdt_gaya_lama(self):
        # Kas berkurang tanpa tercatat sebagai tarikan maupun rugi.
        self.assert_imbang_atau_ditolak('USDT', 'SELL', 100.0, 1.0)


if __name__ == '__main__':
    unittest.main()
