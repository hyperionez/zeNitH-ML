# Technical Indicatirs - code modul 4.2

import pandas as pd
import numpy as np

class TechnicalIndicators:
    @staticmethod
    def calculate_sma(data, period):
        return data.rolling(window=period).mean()

    @staticmethod
    def calculate_ema(data, period):
        return data.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def calculate_rsi(data, period=14):
        """
        RSI dengan smoothing Wilder (EMA alpha=1/period) - ini rumus baku yang
        dipakai TradingView dan exchange. Versi sebelumnya memakai rolling mean
        biasa, yang di data BTC kita meleset rata-rata 7 poin (maks 26) dan
        membalik ambang "RSI<40" pada 16% hari - sinyalnya berlawanan dengan
        chart yang dilihat pengguna.
        """
        delta = data.diff()

        gains = delta.clip(lower=0)
        losses = -delta.clip(upper=0)

        avg_gain = gains.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = losses.ewm(alpha=1 / period, adjust=False).mean()

        # avg_loss == 0 berarti tidak ada penurunan sama sekali -> RSI 100.
        rs = avg_gain / avg_loss.replace(0, float('nan'))
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(100).where(data.notna())

    @staticmethod
    def calculate_macd(data, fast=12, slow=26, signal=9):
        ema_fast = data.ewm(span=fast, adjust=False).mean()
        ema_slow = data.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line

        return macd_line, signal_line, histogram

    @staticmethod
    def calculate_bollinger_bands(data, period=20, std_dev=2):
        middle = data.rolling(window=period).mean()
        std = data.rolling(window=period).std()

        upper = middle + (std_dev * std)
        lower = middle - (std_dev * std) 

        return middle, upper, lower
