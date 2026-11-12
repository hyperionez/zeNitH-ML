"""
Validates transaction inputs before they touch portofolio.json - a bad
manual entry (negative amount, zero price, unknown type) should fail loudly
here instead of silently corrupting the average-cost math downstream.
"""


class ValidationError(ValueError):
    pass


# BUY / SELL  = pemindahan nilai DI DALAM portofolio (tukar USDT <-> coin).
# DEPOSIT / WITHDRAW = modal dari LUAR masuk atau keluar portofolio. Dua tipe ini
# yang membuat "return atas modal" bisa dihitung: tanpa pembeda, setoran dan hasil
# jual coin sama-sama tercatat 'BUY USDT' dan tidak bisa dipisahkan lagi.
TRANSACTION_TYPES = ("BUY", "SELL", "DEPOSIT", "WITHDRAW")

# Tipe yang menambah unit ke holdings vs yang mengurangi.
INFLOW_TYPES = ("BUY", "DEPOSIT")
OUTFLOW_TYPES = ("SELL", "WITHDRAW")


def validate_transaction(symbol, transaction_type, amount, price):
    errors = []

    if not symbol or not isinstance(symbol, str):
        errors.append(f"symbol must be a non-empty string, got {symbol!r}")

    if transaction_type not in TRANSACTION_TYPES:
        errors.append(f"transaction_type must be one of {sorted(TRANSACTION_TYPES)}, "
                      f"got {transaction_type!r}")

    if not isinstance(amount, (int, float)) or isinstance(amount, bool) or amount <= 0:
        errors.append(f"amount must be a positive number, got {amount!r}")

    if not isinstance(price, (int, float)) or isinstance(price, bool) or price <= 0:
        errors.append(f"price must be a positive number, got {price!r}")

    if errors:
        raise ValidationError("; ".join(errors))
    return True


# Posisi yang sebenarnya sudah habis terjual sering menyisakan debu seperti
# -1e-08, baik dari pembulatan float maupun dari catatan transaksi yang berbeda
# satu digit terakhir (mis. beli 0.2718283 lalu jual 0.27182831).
#
# Ambangnya 1e-8 karena bursa mengutip jumlah sampai 8 desimal - itu kuantum
# terkecil yang bisa benar-benar dimiliki. Lebih ketat dari ini (1e-9) akan
# menolak perintah "jual habis" yang sah hanya karena selisih pembulatan, dan
# nilainya toh tidak berarti: 1e-8 coin pada $4.280 setara $0,00004.
DUST_THRESHOLD = 1e-8


def is_dust(amount):
    """
    True kalau `amount` layak dianggap nol.

    Perbandingan mentah `abs(amount) <= DUST_THRESHOLD` tidak cukup: sisa yang
    secara niat tepat 1e-8 tersimpan sebagai 1.0000000001675e-08, jadi lolos dari
    ambangnya. Toleransi relatif kecil di bawah ini menyerap galat representasi
    float tanpa mengubah arti ambangnya (efektifnya 1.00001e-8, setara $0,00004
    untuk aset termahal di portofolio ini).
    """
    return abs(amount) <= DUST_THRESHOLD * (1 + 1e-5)


def validate_sell_amount(symbol, amount, held_amount):
    """
    Pastikan jumlah yang dijual tidak melebihi yang dipegang.

    Tanpa cek ini, SELL berlebih menghasilkan holding negatif DAN realized PnL
    palsu yang langsung ditulis permanen ke portofolio.json serta diakumulasi
    ke realized_pnl_total - seluruh PnL portofolio jadi salah selamanya.

    Toleransi DUST_THRESHOLD dipakai supaya "jual habis" tidak ditolak hanya
    karena selisih pembulatan float di digit terakhir.
    """
    if amount > held_amount + DUST_THRESHOLD:
        raise ValidationError(
            f"cannot sell {amount} {symbol}: only {held_amount} held"
        )
    return True
