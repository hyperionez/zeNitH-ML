# helper functions
import json
import math
import os
import unicodedata


class FileManager:
    def __init__(self, base_path='data'):
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)

        
    def save_json(self, data, filename):
        folder = os.path.dirname(filename)
        if folder:
            os.makedirs(folder, exist_ok=True)
        
        # encoding eksplisit: default Windows (cp1252) tidak bisa menulis
        # ticker non-ASCII seperti 牛来, dan portofolio.json gagal disimpan.
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)
        
        print(f'Saved to {filename}')
    
    def load_json(self, filename):
        try:
            with open(filename, 'r', encoding='utf-8') as f :
                return json.load(f)
        except FileNotFoundError:
            return None

def display_width(text):
    """
    Lebar teks di terminal, bukan jumlah karakter.

    Ticker CJK seperti 牛来 hanya 2 karakter tapi memakan 4 kolom di terminal,
    jadi f'{coin:<8}' menggeser seluruh kolom setelahnya. unicodedata memberi
    tahu karakter mana yang lebar-ganda (kategori 'W' dan 'F').
    """
    return sum(2 if unicodedata.east_asian_width(c) in ('W', 'F') else 1
               for c in str(text))


def pad(text, width):
    """Rata kiri berdasarkan lebar tampilan; minimal satu spasi pemisah."""
    text = str(text)
    return text + ' ' * max(1, width - display_width(text))


class PriceFormatter:
    # Indikator seperti SMA-200 bernilai NaN sampai riwayatnya cukup panjang
    # (coin yang baru listing). Tanpa penanganan ini laporan mencetak "$nan",
    # yang terbaca seperti error padahal datanya memang belum ada.
    NOT_AVAILABLE = "n/a"

    @staticmethod
    def _is_missing(value):
        return value is None or (isinstance(value, float) and math.isnan(value))

    @staticmethod
    def format_price(price):
        if PriceFormatter._is_missing(price):
            return PriceFormatter.NOT_AVAILABLE
        return f"${price:.2f}"
    
    @staticmethod
    def format_percentage(value):
        if PriceFormatter._is_missing(value):
            return PriceFormatter.NOT_AVAILABLE
        return f"{value:+.2f}%"

    @staticmethod
    def format_large_number(num):
        if PriceFormatter._is_missing(num):
            return PriceFormatter.NOT_AVAILABLE
        if abs(num) >= 1e9:
            return f"${num/1e9:.2f}B"
        elif abs(num) >= 1e6:
            return f"${num/1e6:.2f}M"
        elif abs(num) >= 1e3:
            return f"${num/1e3:.2f}K"
        else :
            return f"${num:.2f}"
        
    
    