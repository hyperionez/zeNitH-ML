"""
portoflio tracking system
mengintegrasikan code dari semua module sebelumnya
"""
import copy
import math
import os
import shutil
import time
import pandas as pd
from datetime import datetime
from ..data.fetcher import BinanceFetcher
from ..utils.helpers import PriceFormatter, FileManager, pad
from ..utils.validators import (validate_transaction, validate_sell_amount, is_dust,
                                ValidationError, DUST_THRESHOLD)
from ..config.settings import Config
import requests

class PortofolioTracker:
    # Aset kas portofolio. Bukan posisi investasi: nilainya selalu setara
    # nominalnya, tidak punya cost basis sendiri, dan jadi lawan otomatis dari
    # tiap trade coin (lihat _apply_cash_leg).
    CASH_SYMBOL = 'USDT'

    COINGECKO_API = 'https://api.coingecko.com/api/v3/simple/price'
    DEXSCREENER_API = 'https://api.dexscreener.com/latest/dex/tokens'
    def __init__(self, portofolio_file='portofolio.json'):
        self.portofolio_file = portofolio_file
        self.fetcher = BinanceFetcher()
        self.formatter = PriceFormatter()
        self.file_manager = FileManager()

        self.portofolio = self.load_portofolio()

    def load_portofolio(self):
        data = self.file_manager.load_json(self.portofolio_file)
        if data is None:
            return{
                'holdings' : {},
                'transactions' : [],
                'realized_pnl_total' : 0,
                'external_capital' : 0,
                'created_at' : datetime.now().isoformat(),
                'last_updated' : datetime.now().isoformat()
            }
        data.setdefault('realized_pnl_total', 0)
        # Portofolio yang dibuat sebelum pembukuan modal eksternal ada tidak punya
        # kunci ini. 0 berarti "modal belum diketahui" - return atas modal tidak
        # akan dilaporkan sampai diisi (lihat set_capital_baseline).
        data.setdefault('external_capital', 0)
        return data

    def set_capital_baseline(self, amount, note=''):
        """
        Tetapkan modal eksternal secara manual, untuk riwayat yang tidak bisa
        direkonstruksi.

        Di data lama sebagian besar transaksi dimasukkan pada satu menit yang sama
        (backfill 2026-08-11T10:11), dan setoran tidak terpisah dari hasil jual
        coin - keduanya tercatat 'BUY USDT'. Jadi modal era itu HARUS kamu
        tetapkan sendiri; tidak ada cara menghitungnya dari data yang ada.

        amount adalah modal era lama SAJA. DEPOSIT/WITHDRAW yang sudah tercatat
        ditambahkan di atasnya, bukan ditimpa - kalau ditimpa, setoran yang
        dicatat sebelum baseline ditetapkan diam-diam hilang dari modal. Karena
        total selalu dihitung ulang dari riwayat, memanggil ini lagi untuk
        mengoreksi angka baseline tidak menghitung apa pun dua kali.
        """
        recorded = sum(t.get('external_capital', 0) for t in self.portofolio['transactions'])
        total = amount + recorded
        self.portofolio['external_capital'] = total
        self.portofolio['capital_baseline'] = {
            'amount' : amount,
            'note' : note,
            'set_at' : datetime.now().isoformat(),
        }
        self._save_portofolio()
        print(f'Modal era lama ditetapkan: ${amount:,.2f}' + (f' - {note}' if note else ''))
        print(f'  + modal tercatat (DEPOSIT/WITHDRAW): ${recorded:+,.2f}')
        print(f'  = modal disetor bersih            : ${total:,.2f}')
        return total

    def add_transaction(self, symbol, transaction_type, amount, price,
                        settle_in_usdt=True):
        """
        Catat transaksi. Metode average-cost (bukan FIFO/LIFO): SELL merealisasi
        PnL terhadap avg_entry posisi, dicatat di transaksi dan diakumulasi
        per-coin serta portfolio-wide.

        settle_in_usdt (default True)
            True  : leg USDT diturunkan OTOMATIS. 'BUY SUI $100' langsung
                    mengurangi saldo USDT $100, 'SELL SUI $100' menambahnya.
                    Kamu TIDAK perlu lagi mencatat 'SELL USDT' manual - kalau
                    tetap dicatat, USDT akan berkurang dua kali.
            False : leg kasnya terjadi DI LUAR saldo USDT yang dilacak. Dipakai
                    untuk dua situasi:
                      - beli coin langsung pakai rupiah, tanpa mampir ke USDT
                      - tukar coin ke coin langsung (catat SELL A dan BUY B,
                        keduanya False)
                    Karena uangnya datang dari / pergi ke luar portofolio, nilai
                    ini ikut dihitung sebagai modal eksternal. Untuk swap
                    coin-ke-coin kedua leg saling menghapus, jadi modal bersih
                    tidak berubah - persis seperti yang seharusnya.

        DEPOSIT / WITHDRAW selalu dianggap modal eksternal dan tidak pernah
        menurunkan leg USDT (uangnya memang datang dari luar).
        """
        validate_transaction(symbol, transaction_type, amount, price)

        # Dua bentuk ini membuat cost basis != modal disetor + realized PnL
        # (tests/test_invariants.py). Hanya transaksi BARU yang ditolak: baris
        # lama sejenis tetap bisa di-replay karena _replay tidak lewat sini.
        if symbol == self.CASH_SYMBOL and transaction_type in ('BUY', 'SELL'):
            raise ValidationError(
                f"{transaction_type} {self.CASH_SYMBOL} tidak dicatat sebagai transaksi: "
                f"leg kas dari trade coin sudah otomatis. Uang dari/ke luar -> "
                f"DEPOSIT / WITHDRAW; selisih saldo -> record_loss / record_profit.")
        if symbol != self.CASH_SYMBOL and transaction_type == 'WITHDRAW':
            raise ValidationError(
                f"WITHDRAW hanya untuk {self.CASH_SYMBOL}. Coin yang keluar dari "
                f"portofolio dicatat sebagai SELL dengan settle_in_usdt=False.")

        # Cek saldo di sini, bukan cuma di RiskRules.evaluate_trade: add_transaction
        # dipanggil langsung dari notebook, jadi kalau cek hanya ada di jalur
        # disciplined_trade() seluruh lapisan disiplin bisa dilewati begitu saja.
        if transaction_type in ('SELL', 'WITHDRAW'):
            held = self.portofolio['holdings'].get(symbol, {}).get('amount', 0)
            validate_sell_amount(symbol, amount, held)

        total = price * amount
        derive_usdt_leg = (settle_in_usdt
                           and transaction_type in ('BUY', 'SELL')
                           and symbol != self.CASH_SYMBOL)

        # Jaga saldo USDT supaya tidak pernah minus. Ini kondisi yang kamu
        # khawatirkan: beli pakai rupiah tapi lupa settle_in_usdt=False.
        if derive_usdt_leg and transaction_type == 'BUY':
            cash = self.portofolio['holdings'].get(self.CASH_SYMBOL, {}).get('amount', 0)
            if total > cash + DUST_THRESHOLD:
                raise ValidationError(
                    f"beli {symbol} ${total:,.2f} tapi saldo {self.CASH_SYMBOL} hanya "
                    f"${cash:,.2f}. Kalau dana ini dari luar (mis. beli langsung "
                    f"pakai rupiah), pakai settle_in_usdt=False. Kalau memang dari "
                    f"setoran, catat DEPOSIT dulu."
                )

        transaction = {
            'timestamp' : datetime.now().isoformat(),
            'symbol' : symbol,
            'type' : transaction_type,
            'amount' : amount,
            'price' : price,
            'total' : total,
            'settle_in_usdt' : derive_usdt_leg,
        }

        # Modal eksternal: DEPOSIT/WITHDRAW, plus trade yang leg kasnya di luar.
        external = self._external_capital_of(transaction_type, symbol, total, settle_in_usdt)
        if external:
            transaction['external_capital'] = external

        self._apply_transaction(self.portofolio, transaction)
        self.portofolio['transactions'].append(transaction)
        self._save_portofolio()

        notes = []
        if 'realized_pnl' in transaction:
            notes.append(f"realized {transaction['realized_pnl']:+.2f}")
        if derive_usdt_leg:
            arah = '-' if transaction_type == 'BUY' else '+'
            notes.append(f"{self.CASH_SYMBOL} {arah}${total:,.2f}")
        elif external:
            notes.append(f"modal eksternal {external:+,.2f}")
        note = f" ({', '.join(notes)})" if notes else ""
        print(f"Transaction added : {transaction_type} {amount} {symbol} @ ${price}{note}")

    def _external_capital_of(self, transaction_type, symbol, total, settle_in_usdt):
        """Berapa modal dari luar yang dibawa transaksi ini (0 kalau tidak ada)."""
        if transaction_type == 'DEPOSIT':
            return total
        if transaction_type == 'WITHDRAW':
            return -total
        if not settle_in_usdt and symbol != self.CASH_SYMBOL:
            return total if transaction_type == 'BUY' else -total
        return 0

    def _apply_transaction(self, portofolio, transaction):
        """
        Terapkan satu transaksi yang sudah tervalidasi ke `portofolio`.

        Satu-satunya tempat matematika average-cost hidup. add_transaction dan
        _replay sama-sama lewat sini, jadi membangun ulang holdings dari riwayat
        dijamin memberi hasil yang sama dengan mencatatnya satu per satu.
        Menulis realized_pnl ke `transaction` untuk SELL.
        """
        symbol = transaction['symbol']
        transaction_type = transaction['type']
        amount, price = transaction['amount'], transaction['price']

        external = transaction.get('external_capital', 0)
        if external:
            portofolio['external_capital'] = portofolio.get('external_capital', 0) + external

        holding = portofolio['holdings'].setdefault(symbol, {
            'amount' : 0,
            'total_cost' : 0,
            'avg_entry' : 0,
            'realized_pnl' : 0
        })
        holding.setdefault('realized_pnl', 0)
        if transaction_type in ("BUY", "DEPOSIT", "PROFIT"):
            # PROFIT: unit yang didapat tanpa membayar (airdrop, reward, saldo
            # lebih). Nilainya saat diterima dibukukan sebagai realized PnL dan
            # sekaligus jadi cost basis unit itu - jadi kalau kelak dijual di
            # harga yang sama, tidak ada untung yang terhitung dua kali.
            if transaction_type == "PROFIT":
                gain = amount * price
                transaction['realized_pnl'] = gain
                holding['realized_pnl'] += gain
                portofolio['realized_pnl_total'] += gain
            new_total_cost = holding['total_cost'] + (amount * price)
            new_amount = holding['amount'] + amount

            holding['total_cost'] = new_total_cost
            holding['amount'] = new_amount
            holding['avg_entry'] = new_total_cost / new_amount if new_amount > 0 else 0
        elif transaction_type in ("SELL", "WITHDRAW", "LOSS"):
            # WITHDRAW tidak merealisasi PnL: menarik USDT keluar bukan menjual
            # posisi, jadi tidak ada untung/rugi yang terkunci di situ.
            # LOSS tercatat dengan price 0 (lihat record_loss), jadi rumus yang
            # sama memberi rugi sebesar seluruh cost basis unit yang hilang.
            if transaction_type in ("SELL", "LOSS"):
                realized_pnl = (price - holding['avg_entry']) * amount
                transaction['realized_pnl'] = realized_pnl
                holding['realized_pnl'] += realized_pnl
                portofolio['realized_pnl_total'] += realized_pnl

            holding['amount'] -= amount
            if not is_dust(holding['amount']):
                holding['total_cost'] = holding['avg_entry'] * holding['amount']
            else :
                # Jual habis: nolkan sisa float (-1e-08 dan sejenisnya) supaya
                # posisi kosong tidak ikut muncul sebagai alokasi negatif.
                holding['amount'] = 0
                holding['total_cost'] = 0
                holding['avg_entry'] = 0

        # Leg USDT diterapkan SETELAH sisi coin selesai, supaya kalau sisi coin
        # gagal validasi saldo USDT belum tersentuh.
        if transaction.get('settle_in_usdt'):
            self._apply_cash_leg(portofolio, transaction_type, transaction['total'])

    def _apply_cash_leg(self, portofolio, transaction_type, total):
        """
        Gerakkan saldo USDT sebagai konsekuensi otomatis dari trade coin.

        Sengaja TIDAK dicatat sebagai transaksi terpisah: kalau leg USDT jadi baris
        sendiri, tiap trade tercatat dua kali dan keduanya bisa desinkron - itu
        yang bikin agregat lama tidak imbang (total SELL USDT jauh di bawah total coin BUY).
        Saldo USDT di sini adalah turunan, bukan catatan mandiri.
        """
        cash = portofolio['holdings'].setdefault(self.CASH_SYMBOL, {
            'amount' : 0, 'total_cost' : 0, 'avg_entry' : 1.0, 'realized_pnl' : 0,
        })
        cash['amount'] += -total if transaction_type == 'BUY' else total
        if is_dust(cash['amount']):
            cash['amount'] = 0
        # USDT adalah kas: nilainya selalu setara nominalnya, tidak punya
        # untung/rugi sendiri. avg_entry dipatok 1.0 supaya SELL USDT warisan
        # tidak pernah memunculkan realized PnL palsu.
        cash['avg_entry'] = 1.0
        cash['total_cost'] = cash['amount']

    def reconcile_cash(self, tolerance=0.01):
        """
        Periksa saldo USDT tercatat vs saldo yang seharusnya menurut riwayat:

            setoran - tarikan - belanja coin + hasil jual coin

        Hanya transaksi yang leg kasnya lewat USDT yang dihitung; trade dengan
        settle_in_usdt=False memang tidak menyentuh USDT.

        Berguna karena ketidakcocokan seperti inilah yang diam-diam menggeser
        angka PnL: sebelum leg USDT diturunkan otomatis, agregatnya tidak imbang
        (total SELL USDT jauh di bawah total coin BUY) dan tidak ada yang memberi tahu.

        Returns:
            dict berisi saldo tercatat, saldo seharusnya, selisih, dan `ok`.
        """
        expected = 0.0
        legacy_cash_tx = 0
        for t in self.portofolio['transactions']:
            typ, sym, total = t['type'], t['symbol'], t.get('total', 0)

            if sym == self.CASH_SYMBOL:
                if typ == 'DEPOSIT':
                    expected += total
                elif typ == 'WITHDRAW':
                    expected -= total
                elif typ == 'LOSS':
                    expected -= t['amount']
                elif typ == 'PROFIT':
                    expected += t['amount']
                else:
                    # BUY/SELL USDT manual dari era sebelum leg otomatis.
                    legacy_cash_tx += 1
                    expected += total if typ == 'BUY' else -total
                continue

            # Trade coin: hanya yang settle lewat USDT yang menggerakkan kas.
            # Transaksi lama tidak punya field ini - dulu leg USDT-nya dicatat
            # manual sebagai baris sendiri, jadi jangan dihitung dua kali.
            if not t.get('settle_in_usdt', False):
                continue
            expected -= total if typ == 'BUY' else -total

        actual = self.portofolio['holdings'].get(self.CASH_SYMBOL, {}).get('amount', 0)
        diff = actual - expected
        result = {
            'actual' : actual,
            'expected' : expected,
            'difference' : diff,
            'ok' : abs(diff) <= tolerance,
            'legacy_cash_transactions' : legacy_cash_tx,
        }

        print(f'\nRekonsiliasi {self.CASH_SYMBOL}:')
        print(f'  saldo tercatat   : ${actual:,.2f}')
        print(f'  saldo seharusnya : ${expected:,.2f}')
        print(f'  selisih          : ${diff:+,.2f}  {"OK" if result["ok"] else "<<< TIDAK COCOK"}')
        if legacy_cash_tx:
            print(f'  catatan: {legacy_cash_tx} transaksi {self.CASH_SYMBOL} manual dari era')
            print(f'           sebelum leg otomatis - selisih besar kemungkinan berasal dari situ,')
            print(f'           bukan dari trade baru.')
        return result

    def reconcile_holdings(self, tolerance=0.01):
        """
        Bangun ulang holdings dari nol memakai riwayat transaksi, lalu bandingkan
        dengan holdings yang tersimpan.

        Menangkap hal yang tidak terlihat dari angka portofolio: baris transaksi
        yang amount & price-nya tertukar, holdings yang pernah diedit manual, atau
        transaksi yang hilang. Kalau keduanya berbeda, salah satu dari dua sumber
        kebenaran itu salah - dan riwayatlah yang dipakai untuk menghitung PnL.

        Returns:
            dict {coin: {'stored','rebuilt','difference'}} untuk yang TIDAK cocok.
        """
        rebuilt = {}
        for t in self.portofolio['transactions']:
            sym, typ, amt = t['symbol'], t['type'], t['amount']
            rebuilt.setdefault(sym, 0.0)
            if typ in ('BUY', 'DEPOSIT', 'PROFIT'):
                rebuilt[sym] += amt
            else:
                rebuilt[sym] -= amt
            # Leg USDT yang diturunkan otomatis tidak punya baris sendiri,
            # jadi tambahkan di sini supaya kas ikut terekonstruksi.
            if t.get('settle_in_usdt') and sym != self.CASH_SYMBOL:
                rebuilt.setdefault(self.CASH_SYMBOL, 0.0)
                rebuilt[self.CASH_SYMBOL] += -t['total'] if typ == 'BUY' else t['total']

        mismatch = {}
        for sym in set(list(rebuilt) + list(self.portofolio['holdings'])):
            stored = self.portofolio['holdings'].get(sym, {}).get('amount', 0)
            calc = rebuilt.get(sym, 0.0)
            diff = stored - calc
            if abs(diff) > tolerance:
                mismatch[sym] = {'stored': stored, 'rebuilt': calc, 'difference': diff}

        print('\nRekonsiliasi holdings (tersimpan vs hasil hitung ulang riwayat):')
        if not mismatch:
            print(f'  semua {len(rebuilt)} coin cocok')
        else:
            print(f'  {len(mismatch)} coin TIDAK cocok:')
            for sym, m in sorted(mismatch.items(), key=lambda kv: -abs(kv[1]['difference'])):
                print(f"    {sym:10} tersimpan={m['stored']:>14.6f} "
                      f"riwayat={m['rebuilt']:>14.6f} selisih={m['difference']:+.6f}")
        return mismatch

    def record_loss(self, amount, note, symbol=None):
        """
        Catat kerugian yang tidak berasal dari trade tercatat: fee yang tidak
        pernah dicatat, slippage, selisih saat rekonsiliasi dengan saldo exchange,
        atau token yang hilang / kena hack.

            tracker.record_loss(12.50, 'selisih rekonsiliasi USDT vs exchange')
            tracker.record_loss(120, 'token ABC kena exploit', symbol='ABC')

        Kenapa bukan SELL USDT: SELL USDT memang mengurangi saldo dan cost
        basis, tapi realized PnL-nya +0.00 (USDT selalu bernilai $1). Uangnya
        hilang tanpa tercatat sebagai rugi, dan persamaan pembukuan
            cost basis = modal disetor + realized PnL
        jadi tidak imbang - persis jenis lubang yang sedang kamu tutup.

        LOSS mengurangi holdings DAN membukukan realized PnL negatif sebesar
        cost basis unit yang hilang (untuk USDT: sama dengan jumlahnya).
        Modal disetor tidak berubah - ini rugi, bukan penarikan.
        """
        symbol = symbol or self.CASH_SYMBOL
        if not isinstance(amount, (int, float)) or isinstance(amount, bool) or amount <= 0:
            raise ValidationError(f'amount harus angka positif, bukan {amount!r}')
        if not note or not str(note).strip():
            raise ValidationError('note wajib diisi - jelaskan dari mana kerugian ini, '
                                  'supaya bisa ditelusuri lagi nanti')
        held = self.portofolio['holdings'].get(symbol, {}).get('amount', 0)
        validate_sell_amount(symbol, amount, held)

        transaction = {
            'timestamp' : datetime.now().isoformat(),
            'symbol' : symbol,
            'type' : 'LOSS',
            'amount' : amount,
            'price' : 0,
            'total' : 0,
            'settle_in_usdt' : False,
            'note' : note,
        }
        self._apply_transaction(self.portofolio, transaction)
        self.portofolio['transactions'].append(transaction)
        self._save_portofolio()
        print(f"Kerugian dicatat : {amount} {symbol} (realized {transaction['realized_pnl']:+,.2f}) - {note}")
        return transaction

    def record_profit(self, amount, note, symbol=None, price=None):
        """
        Catat keuntungan yang tidak berasal dari trade tercatat: saldo exchange
        ternyata lebih besar dari buku, airdrop, reward staking, cashback.

            tracker.record_profit(5.20, 'saldo exchange lebih dari buku')
            tracker.record_profit(12, 'airdrop', symbol='ABC', price=0.85)

        Pasangan record_loss: menambah holdings dan membukukan realized PnL
        positif sebesar nilainya saat diterima. Modal disetor tidak berubah.

        JANGAN dipakai untuk membatalkan record_loss yang angkanya salah - itu
        meninggalkan dua catatan yang dua-duanya tidak pernah terjadi. Koreksi
        transaksi LOSS-nya langsung: correct_transaction(nomor, amount=...).
        """
        symbol = symbol or self.CASH_SYMBOL
        if symbol == self.CASH_SYMBOL:
            price = 1.0
        elif price is None:
            raise ValidationError(f'price wajib untuk {symbol}: harga pasar saat diterima, '
                                  f'dipakai sebagai nilai untung dan cost basis-nya')
        for field, v in (('amount', amount), ('price', price)):
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
                raise ValidationError(f'{field} harus angka positif, bukan {v!r}')
        if not note or not str(note).strip():
            raise ValidationError('note wajib diisi - jelaskan dari mana keuntungan ini, '
                                  'supaya bisa ditelusuri lagi nanti')

        transaction = {
            'timestamp' : datetime.now().isoformat(),
            'symbol' : symbol,
            'type' : 'PROFIT',
            'amount' : amount,
            'price' : price,
            'total' : amount * price,
            'settle_in_usdt' : False,
            'note' : note,
        }
        self._apply_transaction(self.portofolio, transaction)
        self.portofolio['transactions'].append(transaction)
        self._save_portofolio()
        print(f"Keuntungan dicatat : {amount} {symbol} (realized {transaction['realized_pnl']:+,.2f}) - {note}")
        return transaction

    # ------------------------------------------------------------------ #
    #  Koreksi riwayat transaksi
    # ------------------------------------------------------------------ #
    CORRECTABLE_FIELDS = ('symbol', 'type', 'amount', 'price', 'settle_in_usdt')

    def list_transactions(self, symbol=None, last=20):
        """
        Tampilkan transaksi beserta nomor indeksnya - nomor inilah yang dipakai
        correct_transaction / delete_transaction.
        """
        rows = [(i, t) for i, t in enumerate(self.portofolio['transactions'])
                if symbol is None or t['symbol'] == symbol]
        for i, t in rows[-last:] if last else rows:
            leg = 'leg USDT' if t.get('settle_in_usdt') else ''
            print(f"#{i:<4} {t['timestamp'][:16]}  {pad(t['symbol'], 9)}{t['type']:<9}"
                  f"{t['amount']:>16,.6f} @ ${t['price']:<12,.6f} = ${t['total']:>10,.2f}  {leg}")
        return rows

    def correct_transaction(self, index, dry_run=False, **changes):
        """
        Perbaiki satu transaksi yang salah input, lalu bangun ulang holdings
        dari seluruh riwayat.

            tracker.correct_transaction(194, amount=1000.1, price=0.10076)
            tracker.correct_transaction(50, price=0.75, dry_run=True)   # lihat dampak dulu

        Field yang bisa diubah: symbol, type, amount, price, settle_in_usdt.
        total dan modal eksternal transaksi itu dihitung ulang otomatis.

        Kenapa dibangun ulang dari riwayat, bukan cuma ditambal di holdings:
        dengan metode average-cost, satu harga beli yang salah ikut menggeser
        avg_entry - dan karena itu juga realized PnL setiap SELL sesudahnya.
        Hanya replay penuh yang memperbaiki semuanya sekaligus.

        Nilai lama disimpan di transaction['corrections'] dan portofolio.json
        di-backup ke backups/ sebelum disimpan.
        """
        txs = copy.deepcopy(self.portofolio['transactions'])
        self._edit_transaction(txs, index, changes)
        return self._commit_history(txs, f'koreksi #{index}', dry_run)

    def delete_transaction(self, index, reason='', dry_run=False):
        """
        Hapus transaksi yang tidak pernah terjadi (mis. tercatat dua kali),
        lalu bangun ulang holdings dari riwayat. Transaksi yang dihapus disimpan
        di portofolio['deleted_transactions'] beserta alasannya.

        Perhatian: nomor indeks transaksi sesudahnya bergeser satu. Jalankan
        list_transactions() lagi sebelum koreksi berikutnya.
        """
        txs = copy.deepcopy(self.portofolio['transactions'])
        removed = self._remove_transaction(txs, index, reason)
        return self._commit_history(txs, f'hapus #{index}', dry_run, deleted=[removed])

    def _edit_transaction(self, txs, index, changes):
        unknown = set(changes) - set(self.CORRECTABLE_FIELDS)
        if unknown:
            raise ValidationError(f"field tidak bisa dikoreksi: {', '.join(sorted(unknown))}. "
                                  f"Yang bisa: {', '.join(self.CORRECTABLE_FIELDS)}")
        if not changes:
            raise ValidationError('tidak ada yang diubah')
        if not 0 <= index < len(txs):
            raise ValidationError(f'transaksi #{index} tidak ada (0..{len(txs) - 1})')

        t = txs[index]
        adjustments = ('LOSS', 'PROFIT')
        if t['type'] in adjustments or changes.get('type') in adjustments:
            return self._edit_adjustment(t, changes)
        before = {k: t.get(k) for k in ('symbol', 'type', 'amount', 'price', 'total',
                                        'settle_in_usdt', 'external_capital') if k in t}
        t.update(changes)
        validate_transaction(t['symbol'], t['type'], t['amount'], t['price'])
        t['total'] = t['amount'] * t['price']

        # Leg USDT hanya untuk trade coin. Transaksi era lama tidak punya kunci
        # settle_in_usdt (leg USDT-nya dulu dicatat manual) dan juga tidak punya
        # modal eksternal - biarkan begitu kecuali kamu mengubahnya eksplisit.
        if 'settle_in_usdt' in t:
            settle = t['settle_in_usdt']
            t['settle_in_usdt'] = (settle and t['type'] in ('BUY', 'SELL')
                                   and t['symbol'] != self.CASH_SYMBOL)
            external = self._external_capital_of(t['type'], t['symbol'], t['total'], settle)
        else:
            external = self._external_capital_of(t['type'], t['symbol'], t['total'], True)
        t.pop('external_capital', None)
        if external:
            t['external_capital'] = external
        t.pop('realized_pnl', None)          # dihitung ulang oleh replay

        t.setdefault('corrections', []).append({
            'at' : datetime.now().isoformat(),
            'before' : before,
        })

    def _edit_adjustment(self, t, changes):
        """Koreksi LOSS / PROFIT: hanya jumlahnya (dan harga untuk PROFIT coin)."""
        allowed = {'amount'} | ({'price'} if t['type'] == 'PROFIT' else set())
        if 'type' in changes or set(changes) - allowed:
            raise ValidationError(
                f"transaksi {t['type']} hanya bisa dikoreksi {', '.join(sorted(allowed))}. "
                f"Untuk mengubah yang lain, hapus dengan delete_transaction lalu catat ulang.")
        for field in changes:
            v = changes[field]
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
                raise ValidationError(f'{field} harus angka positif, bukan {v!r}')

        before = {k: t.get(k) for k in ('amount', 'price', 'total')}
        t.update(changes)
        t['total'] = t['amount'] * t['price']
        t.pop('realized_pnl', None)          # dihitung ulang oleh replay
        t.setdefault('corrections', []).append({
            'at' : datetime.now().isoformat(),
            'before' : before,
        })

    def _remove_transaction(self, txs, index, reason):
        if not 0 <= index < len(txs):
            raise ValidationError(f'transaksi #{index} tidak ada (0..{len(txs) - 1})')
        removed = txs.pop(index)
        removed['deleted'] = {'at': datetime.now().isoformat(), 'index': index, 'reason': reason}
        return removed

    def _replay(self, transactions):
        """
        Bangun holdings dari nol dengan menerapkan ulang setiap transaksi.
        Gagal keras kalau riwayat mustahil (jual melebihi yang dipegang),
        dengan nomor transaksi yang bermasalah.
        """
        rebuilt = {'holdings': {}, 'realized_pnl_total': 0, 'external_capital': 0}
        for i, t in enumerate(transactions):
            if t['type'] in ('SELL', 'WITHDRAW', 'LOSS'):
                held = rebuilt['holdings'].get(t['symbol'], {}).get('amount', 0)
                try:
                    validate_sell_amount(t['symbol'], t['amount'], held)
                except ValidationError as e:
                    raise ValidationError(f'riwayat tidak konsisten di transaksi #{i}: {e}') from None
            t.pop('realized_pnl', None)
            self._apply_transaction(rebuilt, t)

        baseline = self.portofolio.get('capital_baseline')
        if baseline:
            rebuilt['external_capital'] += baseline['amount']
        return rebuilt

    def _commit_history(self, txs, label, dry_run, deleted=()):
        rebuilt = self._replay(txs)
        self._print_history_diff(rebuilt)

        if dry_run:
            print('\n(dry run - tidak ada yang disimpan)')
            return rebuilt

        backup = self._backup_portofolio(label)
        self.portofolio['transactions'] = txs
        self.portofolio['holdings'] = rebuilt['holdings']
        self.portofolio['realized_pnl_total'] = rebuilt['realized_pnl_total']
        self.portofolio['external_capital'] = rebuilt['external_capital']
        if deleted:
            self.portofolio.setdefault('deleted_transactions', []).extend(deleted)
        self._save_portofolio()
        print(f'\n{label} tersimpan. Backup sebelumnya: {backup}')
        return rebuilt

    def _print_history_diff(self, rebuilt):
        old = self.portofolio['holdings']
        new = rebuilt['holdings']
        print(f"\n{'Coin':<10}{'Amount lama':>16}{'Amount baru':>16}"
              f"{'Modal lama':>13}{'Modal baru':>13}{'Realized lama':>15}{'Realized baru':>15}")
        changed = 0
        for coin in sorted(set(old) | set(new), key=str):
            o = old.get(coin, {})
            n = new.get(coin, {})
            fields = ('amount', 'total_cost', 'realized_pnl')
            if all(abs(o.get(f, 0) - n.get(f, 0)) < 1e-6 for f in fields):
                continue
            changed += 1
            print(f"{pad(coin, 10)}{o.get('amount', 0):>16,.6f}{n.get('amount', 0):>16,.6f}"
                  f"{o.get('total_cost', 0):>13,.2f}{n.get('total_cost', 0):>13,.2f}"
                  f"{o.get('realized_pnl', 0):>+15,.2f}{n.get('realized_pnl', 0):>+15,.2f}")
        if not changed:
            print('  (tidak ada holding yang berubah)')

        for key, name in (('realized_pnl_total', 'Realized PnL total'),
                          ('external_capital', 'Modal disetor')):
            o, n = self.portofolio.get(key, 0), rebuilt[key]
            if abs(o - n) > 1e-6:
                print(f'{name}: ${o:,.2f} -> ${n:,.2f}')

    def _backup_portofolio(self, label):
        folder = os.path.join(os.path.dirname(self.portofolio_file) or '.', 'backups')
        os.makedirs(folder, exist_ok=True)
        tag = ''.join(c if c.isalnum() else '_' for c in label)
        path = os.path.join(folder, f"portofolio_{datetime.now():%Y%m%d_%H%M%S}_{tag}.json")
        if os.path.exists(self.portofolio_file):
            shutil.copy2(self.portofolio_file, path)
        return path

    def net_external_capital(self):
        """
        Modal bersih dari luar: DEPOSIT - WITHDRAW, plus trade yang leg kasnya
        di luar saldo USDT (beli pakai rupiah langsung).

        Ini penyebut yang benar untuk menghitung return. 'total_cost' TIDAK bisa
        dipakai karena ikut menyerap laba yang didaur ulang: setelah dua putaran
        untung dari setoran $100, total_cost jadi $300.
        """
        return self.portofolio.get('external_capital', 0)

    
    def reset_portofolio(self):
        self.portofolio = {
            'holdings': {},
            'transactions': [],
            'realized_pnl_total': 0,
            'external_capital': 0,
            'created_at': datetime.now().isoformat(),
            'last_updated': datetime.now().isoformat()
        }
        self._save_portofolio()
        print("Portfolio reset.")

    def _save_portofolio(self):
        self.portofolio['last_updated'] = datetime.now().isoformat()
        self.file_manager.save_json(self.portofolio, self.portofolio_file)

    def _fetch_coingecko_prices(self, coingecko_ids) -> dict:
        """
        Fetch semua id CoinGecko dalam SATU request (endpoint simple/price menerima
        ids dipisah koma). Sebelumnya tiap coin dipanggil terpisah, dan di free tier
        itu cepat kena HTTP 429 -> harga gagal diambil.

        Returns:
            dict : {coingecko_id: harga_usd}. Id yang tidak dikenal CoinGecko
                   tidak muncul di hasil (bukan exception).
        """
        ids = [i for i in dict.fromkeys(coingecko_ids) if i]
        if not ids:
            return {}

        last_error = None
        for attempt in range(Config.MAX_RETRIES):
            try:
                resp = requests.get(self.COINGECKO_API, params={
                    'ids' : ','.join(ids),
                    'vs_currencies' : 'usd'
                }, timeout=Config.REQUEST_TIMEOUT)

                # Tanpa ini, body 429 ({"status": {...}}) lolos sebagai dict dan
                # baru meledak jadi KeyError di pemanggil - pesan errornya menyesatkan.
                if resp.status_code == 429:
                    last_error = 'HTTP 429 rate limited'
                    time.sleep(2 ** attempt)
                    continue
                resp.raise_for_status()

                data = resp.json()
                return {cg_id: payload['usd']
                        for cg_id, payload in data.items()
                        if isinstance(payload, dict) and 'usd' in payload}
            except Exception as e:
                last_error = e
                time.sleep(2 ** attempt)

        print(f'CoinGecko gagal setelah {Config.MAX_RETRIES} percobaan: {last_error}')
        return {}

    def _fetch_coingecko_price(self, coingecko_id: str):
        """Versi single-id, dipakai kalau cuma butuh satu coin."""
        return self._fetch_coingecko_prices([coingecko_id]).get(coingecko_id)

    def _fetch_dexscreener_price(self, coin: str):
        """
        Fallback terakhir untuk token yang tidak listing di Binance maupun CoinGecko
        (token baru / cuma ada di DEX). Harga diambil dari pool DEX dengan likuiditas
        USD terbesar - pool tipis gampang dimanipulasi, jadi jangan pakai yang kecil.

        Butuh contract address di Config.DEX_OVERRIDES. Pencarian lewat ticker saja
        tidak dipakai karena banyak token memakai simbol yang sama.
        """
        address = Config.DEX_OVERRIDES.get(coin)
        if not address:
            return None

        try:
            resp = requests.get(f'{self.DEXSCREENER_API}/{address}',
                                timeout=Config.REQUEST_TIMEOUT)
            resp.raise_for_status()
            pairs = resp.json().get('pairs') or []
        except Exception as e:
            print(f'DexScreener gagal untuk {coin}: {e}')
            return None

        best = None
        for pair in pairs:
            if not pair.get('priceUsd'):
                continue
            liquidity = (pair.get('liquidity') or {}).get('usd') or 0
            if best is None or liquidity > best[0]:
                best = (liquidity, float(pair['priceUsd']), pair.get('dexId'), pair.get('chainId'))

        if best is None:
            print(f'DexScreener tidak punya pool dengan harga untuk {coin}')
            return None

        liquidity, price, dex, chain = best
        print(f'  {coin}: ${price:,.6f} via DexScreener ({dex} @ {chain}, likuiditas ${liquidity:,.0f})')
        return price

    def _resolve_prices(self, binance_prices: dict) -> dict:
        """
        Tentukan harga USD tiap coin yang dipegang, dengan urutan sumber:
          1. USDT                  -> 1.0
          2. COINGECKO_PREFERRED   -> CoinGecko menang atas Binance, karena pair
             Binance-nya merujuk coin lain (LIT = Litentry) atau tidak ada
          3. Binance spot          -> <ticker>USDT
          4. COINGECKO_IDS         -> cadangan kalau Binance tidak menjawab
             (mis. diblokir ISP), supaya satu sumber mati tidak menghapus
             seluruh valuasi
          5. DEX_OVERRIDES         -> DexScreener, untuk token yang tidak
             listing di mana pun

        Returns:
            (prices, missing) : dict {coin: harga_usd}, dan daftar coin yang
            tidak dapat harga dari sumber mana pun.
        """
        held = [coin for coin, h in self.portofolio['holdings'].items() if h['amount'] != 0]

        # Satu panggilan CoinGecko untuk semua yang mungkin butuh, baik sebagai
        # sumber utama (PREFERRED) maupun cadangan saat Binance bermasalah.
        needs_cg = [c for c in held if c in Config.COINGECKO_PREFERRED]
        binance_missing = [c for c in held
                           if c != 'USDT'
                           and c not in Config.COINGECKO_PREFERRED
                           and not (binance_prices and f'{c}USDT' in binance_prices)]
        needs_cg += [c for c in binance_missing if c in Config.COINGECKO_IDS]

        cg_prices = {}
        if needs_cg:
            if binance_missing:
                print(f'Binance tidak menjawab untuk {len(binance_missing)} coin '
                      f'- mencoba CoinGecko sebagai cadangan')
            cg_prices = self._fetch_coingecko_prices(
                [Config.COINGECKO_IDS[c] for c in needs_cg if c in Config.COINGECKO_IDS])

        def from_coingecko(coin):
            cg_id = Config.COINGECKO_IDS.get(coin)
            return cg_prices.get(cg_id) if cg_id else None

        prices = {}
        missing = []
        for coin in held:
            if coin == 'USDT':
                prices[coin] = 1.0
                continue

            if coin in Config.COINGECKO_PREFERRED:
                price = from_coingecko(coin)
                if price is not None:
                    prices[coin] = price
                    continue

            symbol = f'{coin}USDT'
            if binance_prices and symbol in binance_prices:
                prices[coin] = binance_prices[symbol]['price']
                continue

            price = from_coingecko(coin)
            if price is not None:
                prices[coin] = price
                continue

            price = self._fetch_dexscreener_price(coin)
            if price is not None:
                prices[coin] = price
                continue

            missing.append(coin)

        return prices, missing

    def get_current_valuation(self):
        """
        get real time portofolio evaluation
        menggunakan binance fetcher dari data module
        """
        if not self.portofolio['holdings']:
            print(f'portofolio is empty')
            return None
        
        symbols = [f'{coin}USDT' for coin in self.portofolio['holdings'].keys() if coin != 'USDT']

        current_prices = self.fetcher.fetch_multiple_prices(symbols)
        resolved_prices, missing_prices = self._resolve_prices(current_prices)
        valuation = {
            'position' : [],
            'total_value' : 0,
            'total_cost' : 0,
            'total_pnl' : 0,
            'timestamp' : datetime.now().isoformat(),
            # Coin yang dipegang tapi tidak dapat harga. Selama daftar ini tidak
            # kosong, total_value di bawah TIDAK mewakili seluruh portofolio -
            # pemanggil wajib memberi tahu pengguna, jangan cuma diam.
            'missing_prices' : missing_prices,
        }

        for coin, holding in self.portofolio['holdings'].items():
            if holding['amount'] == 0:
                continue

            if coin not in resolved_prices:
                continue   # sudah tercatat di valuation['missing_prices']

            current_price = resolved_prices[coin]

            position_value = holding['amount'] * current_price
            cost_basis = holding['total_cost']
            pnl_amount = position_value - cost_basis
            pnl_pct = (pnl_amount/cost_basis * 100) if cost_basis > 0 else 0

            position = {
                'coin' : coin,
                'amount' : holding['amount'],
                'avg_entry' : holding['avg_entry'],
                'current_price' : current_price,
                'position_value': position_value,
                'cost_basis' : cost_basis,
                'pnl_amount' : pnl_amount,
                'pnl_pct' : pnl_pct,
                'realized_pnl' : holding.get('realized_pnl', 0)
            }


            valuation['position'].append(position)
            valuation['total_value'] += position_value
            valuation['total_cost'] += cost_basis

        valuation['total_pnl'] = valuation['total_value'] - valuation['total_cost']
        valuation['total_pnl_pct'] = (valuation['total_pnl'] / valuation['total_cost'] * 100) if valuation['total_cost'] > 0 else 0

        # Unrealized PnL above is vs. open-position cost basis only. Realized PnL
        # is money already locked in from past sells and isn't reflected in total_cost/total_value.
        valuation['total_realized_pnl'] = self.portofolio.get('realized_pnl_total', 0)
        valuation['total_pnl_incl_realized'] = valuation['total_pnl'] + valuation['total_realized_pnl']

        # Return atas MODAL - inilah angka yang menjawab "dari uang yang saya
        # setor, saya untung berapa?".
        #
        # total_pnl_pct di atas TIDAK menjawab itu: penyebutnya total_cost yang
        # ikut menyerap laba daur ulang, dan pembilangnya hanya unrealized. Begitu
        # posisi ditutup kembali ke USDT, angkanya selalu +0.00% baik kamu untung
        # 200% maupun rugi 40%.
        capital = self.net_external_capital()
        valuation['net_capital'] = capital
        if capital > 0:
            valuation['pnl_vs_capital'] = valuation['total_value'] - capital
            valuation['return_on_capital_pct'] = valuation['pnl_vs_capital'] / capital * 100
        else:
            # Modal belum diketahui (riwayat lama tanpa DEPOSIT/WITHDRAW).
            # None, bukan 0, supaya tidak terbaca sebagai "untung nol".
            valuation['pnl_vs_capital'] = None
            valuation['return_on_capital_pct'] = None

        for position in valuation['position']:
            position['allocation_pct'] = (position['position_value'] / valuation['total_value'] * 100) if valuation['total_value'] > 0 else 0
            # Alokasi atas MODAL: porsi uang yang kamu taruh di coin ini, dihitung
            # dari cost basis sehingga naik-turun harga (unrealized PnL) tidak
            # ikut menggeser angkanya. Selisihnya dengan allocation_pct adalah
            # drift - seberapa jauh pasar sudah mengubah bobot yang kamu pilih.
            position['cost_allocation_pct'] = (position['cost_basis'] / valuation['total_cost'] * 100) if valuation['total_cost'] > 0 else 0
            position['allocation_drift_pct'] = position['allocation_pct'] - position['cost_allocation_pct']

        return valuation
    
    def display_summary(self, valuation=None):
        if valuation is None:
            valuation = self.get_current_valuation()
        
        if valuation is None:
            return 

        missing = valuation.get('missing_prices') or []
        held_count = len([c for c, h in self.portofolio['holdings'].items() if h['amount'] != 0])

        print('\n' + '='*80)
        print('PORTOFOLIO SUMMARY')
        print('\n' + '='*80)

        # Peringatan ditaruh DI DALAM blok summary, bukan sebagai print terpisah
        # sebelumnya: kalau sumber harga mati, angka total di bawah terlihat sama
        # meyakinkannya dengan summary yang sehat dan gampang disalahpahami.
        if missing:
            print()
            print(' ' + '!'*76)
            print(f' !! VALUASI TIDAK LENGKAP: {len(missing)} dari {held_count} posisi tidak dapat harga')
            print(f' !! Tidak terhitung: {", ".join(missing)}')
            print(' !! Angka di bawah HANYA mencakup posisi yang berhasil dihargai, jadi')
            print(' !! total & alokasi lebih rendah dari yang sebenarnya. Jangan dipakai')
            print(' !! mengambil keputusan sampai semua harga tersedia.')
            print(' ' + '!'*76)
        print(f'\n Total Portofolio value{" (SEBAGIAN)" if missing else ""}: {self.formatter.format_price(valuation["total_value"])}')
        print(f'\n Total Cost Basis: {self.formatter.format_price(valuation["total_cost"])}')
        # Persen di baris ini sengaja diberi keterangan: ini kenaikan harga posisi
        # yang masih terbuka, BUKAN return portofolio.
        print(f'\n Unrealized PnL (posisi terbuka): {self.formatter.format_price(valuation["total_pnl"])} ({self.formatter.format_percentage(valuation["total_pnl_pct"])} vs cost basis)')
        print(f'\n Realized PnL (locked in from past sells): {self.formatter.format_price(valuation["total_realized_pnl"])}')
        print(f'\n Total PnL (realized + unrealized): {self.formatter.format_price(valuation["total_pnl_incl_realized"])}')

        if valuation.get('return_on_capital_pct') is not None:
            print(f'\n Modal disetor (bersih): {self.formatter.format_price(valuation["net_capital"])}')
            print(f' RETURN ATAS MODAL: {self.formatter.format_price(valuation["pnl_vs_capital"])} '
                  f'({self.formatter.format_percentage(valuation["return_on_capital_pct"])})')
        else:
            print(f'\n Modal disetor (bersih): belum diketahui - return atas modal tidak bisa dihitung.')
            print(f'   Catat DEPOSIT/WITHDRAW ke depan, dan tetapkan modal riwayat lama')
            print(f'   dengan tracker.set_capital_baseline(jumlah, "catatan").')
        # Lebar kolom di header HARUS sama dengan baris data di bawah, termasuk
        # ruang untuk tanda '$'. Angka seperti $73,480.0026 butuh 12 kolom, jadi
        # kolom harga 13 supaya tidak pernah menempel ke kolom berikutnya.
        # 'Modal'       = uang yang ditaruh di coin ini dalam $ (cost basis).
        # 'Alloc Nilai' = bobot menurut harga sekarang (termasuk PnL).
        # 'Alloc Modal' = bobot menurut uang yang ditaruh (cost basis, tanpa PnL).
        # 'Drift'       = selisih keduanya, dalam poin persen.
        width = 127
        print(f"\n{'Coin':<9}{'Amount':<12}{'Avg Entry':<13}{'Current':<13}{'Value':<16}{'Modal':<16}{'PnL':<22}"
              f"{'Alloc Nilai':<13}{'Alloc Modal':<13}{'Drift':<7}")
        print('='*width)
        # Tampilkan hanya posisi yang alokasinya masih > 0.0% setelah dibulatkan ke
        # bawah pada presisi tampilan (1 desimal). valuation['position'] sendiri
        # tidak diubah, jadi data di notebook tetap lengkap.
        sorted_positions = sorted(
            (p for p in valuation['position'] if math.floor(p['allocation_pct'] * 10) / 10 > 0),
            key=lambda x: x['allocation_pct'],
            reverse=True
        )
        for pos in sorted_positions:
            # PnL dalam $ dan %, mis. '-$31.55 (-19.89%)'. Tanda ditaruh di depan
            # '$' supaya rugi tidak terbaca '$-31.55'.
            pnl = (f"{'-' if pos['pnl_amount'] < 0 else '+'}${abs(pos['pnl_amount']):,.2f} "
                   f"({self.formatter.format_percentage(pos['pnl_pct'])})")
            # pad() bukan f-string :<9 karena ticker CJK (牛来) lebar-ganda di
            # terminal dan menggeser seluruh kolom setelahnya.
            print(f"{pad(pos['coin'], 9)}"
                  f"{pos['amount']:<12.4f}"
                  f"${pos['avg_entry']:<12,.4f}"
                  f"${pos['current_price']:<12,.4f}"
                  f"${pos['position_value']:<15,.4f}"
                  f"${pos['cost_basis']:<15,.4f}"
                  f"{pnl:<22}"
                  f"{pos['allocation_pct']:>10.1f}%  "
                  f"{pos['cost_allocation_pct']:>10.1f}%  "
                  f"{pos['allocation_drift_pct']:>+6.1f}"
                  )
        print('='*width)
        print(' Modal = uang yang ditaruh di coin ini (cost basis, PnL tidak dihitung)')
        print(' Alloc Nilai = bobot menurut harga sekarang | Alloc Modal = bobot menurut Modal')
        print(' Drift = Alloc Nilai - Alloc Modal, dalam poin persen')
        if missing:
            print(f' Ingat: {len(missing)} posisi tidak terhitung di atas '
                  f'({", ".join(missing)}) - total belum lengkap.')
            print('='*width)

