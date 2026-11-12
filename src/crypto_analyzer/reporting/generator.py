from datetime import datetime 
import pandas as pd
from..portofolio.tracker import PortofolioTracker
from ..data.fetcher import BinanceFetcher
from ..analysis.indicators import TechnicalIndicators
from ..utils.helpers import PriceFormatter
from ..config.settings import Config

class ReportGenerator:
    def __init__(self, tracker=None):
        """
        tracker: bagikan satu PortofolioTracker dari pemanggil. Kalau tiap
        komponen bikin instance sendiri, masing-masing memegang salinan
        portofolio.json di memori - setelah sebuah transaksi dicatat, komponen
        lain masih memakai holdings lama sampai proses di-restart.
        """
        self.portofolio = tracker or PortofolioTracker()
        self.fetcher = BinanceFetcher()
        self.indicators = TechnicalIndicators()
        self.formatter = PriceFormatter()

    def generate_market_summary(self, symbols=None):
        if symbols is None:
            symbols = Config.DEFAULT_SYMBOL
        
        prices = self.fetcher.fetch_multiple_prices(symbols)

        if not prices:
            return "Unable to fetch data"
        
        reports = []
        reports.append("="*60)
        reports.append("DAILY MARKET")
        reports.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        reports.append("="*60)
        reports.append("")

        reports.append(f"{'Symbol':<10} {'Price':<15} {'Status':<10}")
        reports.append("-"*60)

        for symbol, data in sorted(prices.items()):
            coin = symbol.replace("USDT", "")
            price = self.formatter.format_price(data['price'])
            status = "Active"
            reports.append(f"{coin:<10} {price:<15} {status:<10}")
        
        reports.append("")
        reports.append(f"Total symbols tracked: {len(prices)}")
        reports.append("="*60)

        return "\n".join(reports)
    
    def generate_portofolio_report(self):
        valuation = self.portofolio.get_current_valuation()
        if not valuation:
            return "No portofolio data available"
        reports = []
        reports.append("="*80)
        reports.append("PORTOFOLIO PERFORMANCE REPORT")
        reports.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        reports.append("="*80)
        reports.append("")
        reports.append("OVERALL")
        reports.append("-"*80)
        reports.append(f'Total Value: {self.formatter.format_price(valuation["total_value"])}')
        reports.append(f'Cost Basis: {self.formatter.format_price(valuation["total_cost"])}')
        reports.append(f'Total PnL: {self.formatter.format_price(valuation["total_pnl"])} ({self.formatter.format_percentage(valuation["total_pnl_pct"])})')

        reports.append("")
        reports.append("POSITIONS")
        reports.append("-"*80)
        reports.append(f"{'Coin':<8} {'Amount':<12} {'Avg Entry':<12} {'Current':<12} {'P&L %':<12} {'Allocation':<10}")
        reports.append("-"*80)
        sorted_positions = sorted(valuation['position'], key=lambda x: x['allocation_pct'], reverse=True)
        for pos in sorted_positions:
            reports.append(
                f"{pos['coin']:<8}"
                f"{pos['amount']:<12.4f}"
                f"{pos['avg_entry']:<11,.2f}"
                f"{pos['current_price']:<11,.2f}"
                f"{self.formatter.format_percentage(pos['pnl_pct']):<12}"
                f"{pos['allocation_pct']:.1f}%"
            )

        return "\n".join(reports)
    
    def generate_technical_signals(self, symbol='BTCUSDT', days=30):
        try:
            coin = symbol.replace("USDT", "").lower()
            df = pd.read_csv(f'{Config.DATA_FOLDER}/{coin}_historical_1d.csv', parse_dates=['timestamp'])
            df.set_index('timestamp', inplace=True)
        except Exception as e:
            return f"Unable to load data for {symbol}: {e}"
    
        df['sma_20'] = self.indicators.calculate_sma(df['close'], 20)
        df['sma_50'] = self.indicators.calculate_sma(df['close'], 50)
        df['sma_200'] = self.indicators.calculate_sma(df['close'], 200)
        df['ema_20'] = self.indicators.calculate_ema(df['close'], 20)
        df['ema_50'] = self.indicators.calculate_ema(df['close'], 50)
        df['ema_200'] = self.indicators.calculate_ema(df['close'], 200)
        df['rsi'] = self.indicators.calculate_rsi(df['close'])
        df['macd'], df['macd_signal'], df['macd_hist'] = self.indicators.calculate_macd(df['close'])
        latest = df.iloc[-1]
        reports = []
        reports.append("="*60)
        reports.append(F"TECHNICAL ANALYSIS - {symbol}")
        reports.append(f"Analysis Date: {latest.name.strftime('%Y-%m-%d')}")
        reports.append("="*60)
        reports.append("")
        reports.append("CURRENT PRICE")
        reports.append("-"*60)
        reports.append(f"Price: {self.formatter.format_price(latest['close'])}")

        reports.append("")
        reports.append("MOVING AVERAGES")
        reports.append("-"*60)
        reports.append(f"SMA 20: {self.formatter.format_price(latest['sma_20'])}")
        reports.append(f"SMA 50: {self.formatter.format_price(latest['sma_50'])}")
        reports.append(f"SMA 200: {self.formatter.format_price(latest['sma_200'])}")
        reports.append(f"EMA 20: {self.formatter.format_price(latest['ema_20'])}")
        reports.append(f"EMA 50: {self.formatter.format_price(latest['ema_50'])}")
        reports.append(f"EMA 200: {self.formatter.format_price(latest['ema_200'])}")
        reports.append("-"*60)

        if latest['close'] > latest['sma_20'] > latest['sma_50']:
            trend = 'STRONG BULLISH'
        elif latest['close'] > latest['sma_20']:
            trend = "BULLISH"
        elif latest['close'] < latest['sma_20'] < latest['sma_50']:
            trend = "STRONG BEARISH"
        elif latest['close'] < latest['sma_20']:
            trend = "BEARISH"
        else:
            trend = "NEUTRAL"

        reports.append(f'Trend: {trend}')

        reports.append("")
        reports.append("RSI (14)")
        reports.append("-"*60)
        reports.append(f"Value: {latest['rsi']:.2f}")

        if latest['rsi'] < 30:
            rsi_signal = "OVERSOLD (Buy Signal)"
        elif latest['rsi'] > 70:
            rsi_signal = "OVERBOUGHT (Sell Signal)"
        else : 
            rsi_signal = "NEUTRAL"
        
        reports.append(f"Signal: {rsi_signal}")
        reports.append("")
        reports.append("MACD")
        reports.append("-"*60)
        reports.append(f"MACD Line: {latest['macd']:.2f}")
        reports.append(f"Signal Line: {latest['macd_signal']:.2f}")
        reports.append(f"Histogram : {latest['macd_hist']:.2f}")

        if latest['macd'] > latest['macd_signal']:
            macd_signal = 'BULLISH'
        else:
            macd_signal="BEARISH"
        
        reports.append(f'Signal: {macd_signal}')

        reports.append("RECOMMENDATION")
        reports.append("-"*60)
        signals = {
            'bullish' : 0,
            'bearish' : 0
        }

        if latest['close'] > latest['sma_20']:
            signals['bullish'] +=1
        else:
            signals['bearish'] += 1
        
        if latest['rsi'] < 40:
            signals['bullish'] +=1 
        elif latest['rsi'] > 60:
            signals['bearish'] += 1
        
        if latest['macd'] > latest['macd_signal']:
            signals['bullish'] +=1 
        else:
            signals['bearish'] +=1 
        
        if signals['bullish'] >= 2:
            recommendation = "BUY - Multiple bullish signals detected"
        elif signals['bearish'] >= 2:
            recommendation = "SELL - Multiple bearish signals detected"
        else:
            recommendation = "HOLD - Mixed signals, wait for confirmation"
        
        reports.append(recommendation)
        reports.append("")
        reports.append("="*60)

        return "\n".join(reports)
    
    def generate_full_report(self):
        sections = []
        sections.append("="*80)
        sections.append("CRYPTO TRADING ANALYSIS REPORT")
        sections.append(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        sections.append("="*80)

        sections.append(self.generate_market_summary())

        sections.append(self.generate_portofolio_report())

        for symbol in Config.DEFAULT_SYMBOL:
            sections.append(self.generate_technical_signals(symbol))
        
        sections.append("")
        sections.append("="*80)
        sections.append("DISCLAIMER")
        sections.append("-"*80)
        sections.append("This report is generated automatically for information")
        sections.append("Not financial advice. Always do your own research")
        sections.append('='*80)
        return "\n".join(sections)
    
    def save_report(self, report_content, filename=None):
        if filename is None:
            filename = f"reports/report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        import os
        os.makedirs('reports', exist_ok=True)

        # encoding eksplisit: default Windows (cp1252) gagal menulis ticker
        # non-ASCII seperti 测试 dan seluruh laporan ikut batal.
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"Report saved to {filename}")
        return filename
    
    def generate_and_save(self):
        report = self.generate_full_report()
        filename = self.save_report(report)

        print(report)
        return filename
        

        
