from .generator import ReportGenerator
from ..data.fetcher import BinanceFetcher
from ..config.settings import Config
from ..utils.helpers import FileManager
from ..portofolio.tracker import PortofolioTracker
from ..utils.helpers import PriceFormatter
from ..analysis.indicators import TechnicalIndicators
from ..visualization import charts

import pandas as pd
from datetime import datetime
import os

# ------------------------------------------------------------------ #
#  Shared CSS — dark crypto dashboard theme
# ------------------------------------------------------------------ #
_CSS = """
* { margin:0; padding:0; box-sizing:border-box; }
body {
    background:#0d1117; color:#e6edf3;
    font-family:'Segoe UI', Arial, sans-serif;
    padding:28px; min-height:100vh;
}
h1  { font-size:26px; font-weight:700; margin-bottom:4px; }
h2  { font-size:14px; color:#8b949e; margin-bottom:24px; }
h3  { font-size:12px; font-weight:600; color:#8b949e;
      text-transform:uppercase; letter-spacing:1px; margin-bottom:14px; }
.section        { margin-bottom:32px; }
.section-title  { font-size:18px; font-weight:600; margin-bottom:16px; color:#e6edf3; }
.header         { border-bottom:1px solid #21262d; padding-bottom:20px; margin-bottom:28px; }
.grid           { display:grid; grid-template-columns:repeat(auto-fit, minmax(200px,1fr));
                  gap:16px; margin-bottom:20px; }
.card           { background:#161b22; border:1px solid #21262d; border-radius:10px; padding:20px; }
.card.wide      { grid-column:1 / -1; }
.metric-label   { font-size:11px; color:#8b949e; text-transform:uppercase;
                  letter-spacing:0.6px; margin-bottom:8px; }
.metric-value   { font-size:28px; font-weight:700; line-height:1; }
.metric-sub     { font-size:13px; color:#8b949e; margin-top:6px; }
.positive { color:#3fb950; }
.negative { color:#f85149; }
.neutral  { color:#d29922; }
table   { width:100%; border-collapse:collapse; font-size:14px; }
thead tr{ border-bottom:2px solid #30363d; }
th { padding:10px 14px; text-align:left; color:#8b949e;
     font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:0.5px; }
tbody tr        { border-bottom:1px solid #21262d; }
tbody tr:hover  { background:#1c2128; }
td { padding:12px 14px; }
.badge {
    display:inline-block; padding:4px 12px; border-radius:20px;
    font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.5px;
}
.badge.buy     { background:#1a4731; color:#3fb950; border:1px solid #2ea043; }
.badge.sell    { background:#4b1113; color:#f85149; border:1px solid #da3633; }
.badge.hold    { background:#3d2c00; color:#d29922; border:1px solid #9e6a03; }
.badge.active  { background:#1a3a5c; color:#58a6ff; border:1px solid #388bfd; }
.rsi-track     { background:#21262d; border-radius:4px; height:8px; margin-top:10px; position:relative; }
.rsi-fill      { height:8px; border-radius:4px; }
.rsi-markers   { display:flex; justify-content:space-between;
                 font-size:10px; color:#8b949e; margin-top:4px; }
.footer { margin-top:32px; padding-top:16px; border-top:1px solid #21262d;
          font-size:12px; color:#8b949e; }
"""


def _wrap(title: str, body: str) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>{title}</title>
<style>{_CSS}</style>
</head>
<body>
{body}
<div class="footer">Generated: {ts} &nbsp;|&nbsp; Crypto Portfolio Manager</div>
</body>
</html>"""


def _cls(val: float) -> str:
    return "positive" if val >= 0 else "negative"

def _arrow(val: float) -> str:
    return "▲" if val >= 0 else "▼"

def _fmt_val(val, formatter):
    return formatter.format_price(val) if not pd.isna(val) else "—"


class HTMLGenerator(ReportGenerator):
    REPORTS_DIR = "reports"

    def __init__(self, tracker=None):
        """
        tracker: bagikan satu PortofolioTracker dari pemanggil. Kalau tiap
        komponen bikin instance sendiri, masing-masing memegang salinan
        portofolio.json di memori - setelah sebuah transaksi dicatat, komponen
        lain masih memakai holdings lama sampai proses di-restart.
        """
        self.fetcher    = BinanceFetcher()
        self.portofolio = tracker or PortofolioTracker()
        self.formatter  = PriceFormatter()
        self.indicators = TechnicalIndicators()
        os.makedirs(self.REPORTS_DIR, exist_ok=True)
        print("HTMLGenerator ready")

    # ------------------------------------------------------------------ #
    #  1. MARKET SUMMARY
    # ------------------------------------------------------------------ #
    def generate_html_reports_summary(self, symbols=None) -> str:
        if symbols is None:
            symbols = Config.DEFAULT_SYMBOL

        prices = self.fetcher.fetch_multiple_prices(symbols)
        if not prices:
            return _wrap("Market Summary", "<p>Unable to fetch market data.</p>")

        rows = ""
        for sym in sorted(prices):
            coin  = sym.replace("USDT", "")
            price = prices[sym]["price"]
            rows += f"""
            <tr>
                <td><strong>{coin}</strong></td>
                <td style="color:#8b949e">{sym}</td>
                <td><strong>{self.formatter.format_price(price)}</strong></td>
                <td><span class="badge active">Active</span></td>
            </tr>"""

        body = f"""
        <div class="header">
            <h1>Market Summary</h1>
            <h2>{datetime.now().strftime('%A, %d %B %Y  –  %H:%M:%S')}</h2>
        </div>
        <div class="section">
            <div class="card">
                <h3>Live Prices ({len(prices)} symbols)</h3>
                <table>
                    <thead><tr>
                        <th>Coin</th><th>Symbol</th><th>Price (USD)</th><th>Status</th>
                    </tr></thead>
                    <tbody>{rows}</tbody>
                </table>
            </div>
        </div>"""

        return _wrap("Market Summary", body)

    # ------------------------------------------------------------------ #
    #  2. PORTFOLIO REPORT
    # ------------------------------------------------------------------ #
    def generate_portofolio_html(self) -> str:
        val = self.portofolio.get_current_valuation()
        if not val:
            return _wrap("Portfolio Report", "<p>No portfolio data available.</p>")

        tv   = val["total_value"]
        tc   = val["total_cost"]
        pnl  = val["total_pnl"]
        pct  = val["total_pnl_pct"]

        metrics = f"""
        <div class="grid">
            <div class="card">
                <div class="metric-label">Portfolio Value</div>
                <div class="metric-value">{self.formatter.format_price(tv)}</div>
            </div>
            <div class="card">
                <div class="metric-label">Cost Basis</div>
                <div class="metric-value">{self.formatter.format_price(tc)}</div>
            </div>
            <div class="card">
                <div class="metric-label">Total P&amp;L</div>
                <div class="metric-value {_cls(pnl)}">
                    {_arrow(pnl)} {self.formatter.format_price(abs(pnl))}
                </div>
                <div class="metric-sub {_cls(pnl)}">{pct:+.2f}%</div>
            </div>
        </div>"""

        rows = ""
        for pos in sorted(val["position"], key=lambda x: x["allocation_pct"], reverse=True):
            c = _cls(pos["pnl_amount"])
            rows += f"""
            <tr>
                <td><strong>{pos['coin']}</strong></td>
                <td style="color:#8b949e">{pos['amount']:.6f}</td>
                <td>{self.formatter.format_price(pos['avg_entry'])}</td>
                <td>{self.formatter.format_price(pos['current_price'])}</td>
                <td>{self.formatter.format_price(pos['position_value'])}</td>
                <td class="{c}">{_arrow(pos['pnl_amount'])} {self.formatter.format_price(abs(pos['pnl_amount']))}</td>
                <td class="{c}"><strong>{pos['pnl_pct']:+.2f}%</strong></td>
                <td>{pos['allocation_pct']:.1f}%</td>
                <td>{pos['cost_allocation_pct']:.1f}%</td>
            </tr>"""

        allocation_chart = charts.img_tag(charts.allocation_pie_base64(val), alt="Allocation")
        equity_chart = charts.img_tag(charts.equity_curve_base64(), alt="Equity curve")

        body = f"""
        <div class="header">
            <h1>Portfolio Report</h1>
            <h2>{datetime.now().strftime('%A, %d %B %Y  –  %H:%M:%S')}</h2>
        </div>
        <div class="section">{metrics}</div>
        <div class="section">
            <div class="grid">
                <div class="card">
                    <h3>Allocation</h3>
                    {allocation_chart}
                </div>
                <div class="card">
                    <h3>Equity Curve</h3>
                    {equity_chart}
                </div>
            </div>
        </div>
        <div class="section">
            <div class="card wide">
                <h3>Positions</h3>
                <table>
                    <thead><tr>
                        <th>Coin</th><th>Amount</th><th>Avg Entry</th><th>Current</th>
                        <th>Value</th><th>P&amp;L $</th><th>P&amp;L %</th><th>Alloc (Nilai)</th><th>Alloc (Modal)</th>
                    </tr></thead>
                    <tbody>{rows}</tbody>
                </table>
            </div>
        </div>"""

        return _wrap("Portfolio Report", body)

    # ------------------------------------------------------------------ #
    #  3. TECHNICAL SIGNALS
    # ------------------------------------------------------------------ #
    def generate_signals_html(self, symbol: str = "BTCUSDT",
                              historical_folder: str = None) -> str:
        coin     = symbol.replace("USDT", "").lower()
        historical_folder = historical_folder or Config.DATA_FOLDER
        csv_path = f"{historical_folder}/{coin}_historical_1d.csv"

        try:
            df = pd.read_csv(csv_path, parse_dates=["timestamp"])
            df.set_index("timestamp", inplace=True)
        except Exception:
            return _wrap("Technical Signals",
                f"<div class='card'><p>No historical data for {symbol}."
                " Run collect_historical_data first.</p></div>")

        if len(df) < 20:
            return _wrap("Technical Signals",
                f"<div class='card'><p>Only {len(df)} rows — need at least 200 days for full signals.</p></div>")

        df["sma_20"]  = self.indicators.calculate_sma(df["close"], 20)
        df["sma_50"]  = self.indicators.calculate_sma(df["close"], 50)
        df["sma_200"] = self.indicators.calculate_sma(df["close"], 200)
        df["ema_20"]  = self.indicators.calculate_ema(df["close"], 20)
        df["ema_50"]  = self.indicators.calculate_ema(df["close"], 50)
        df["ema_200"] = self.indicators.calculate_ema(df["close"], 200)
        df["rsi"]     = self.indicators.calculate_rsi(df["close"])
        df["macd"], df["macd_signal"], df["macd_hist"] = self.indicators.calculate_macd(df["close"])

        latest = df.iloc[-1]
        close  = latest["close"]
        rsi    = latest["rsi"] if not pd.isna(latest["rsi"]) else 50.0

        # trend
        sma20_ok = not pd.isna(latest["sma_20"])
        sma50_ok = not pd.isna(latest["sma_50"])
        if sma20_ok and sma50_ok:
            if   close > latest["sma_20"] > latest["sma_50"]: trend, tcls = "STRONG BULLISH", "positive"
            elif close > latest["sma_20"]:                     trend, tcls = "BULLISH",        "positive"
            elif close < latest["sma_20"] < latest["sma_50"]: trend, tcls = "STRONG BEARISH", "negative"
            else:                                               trend, tcls = "BEARISH",        "negative"
        else:
            trend, tcls = "N/A", "neutral"

        # rsi
        rsi_color = "#3fb950" if rsi < 30 else ("#f85149" if rsi > 70 else "#d29922")
        rsi_cls   = "positive" if rsi < 30 else ("negative" if rsi > 70 else "neutral")
        rsi_text  = "OVERSOLD — Buy Signal" if rsi < 30 else ("OVERBOUGHT — Sell Signal" if rsi > 70 else "NEUTRAL")

        # macd
        if not pd.isna(latest["macd"]) and not pd.isna(latest["macd_signal"]):
            macd_sig  = "BULLISH" if latest["macd"] > latest["macd_signal"] else "BEARISH"
            macd_cls  = "positive" if macd_sig == "BULLISH" else "negative"
            macd_badge = "buy" if macd_sig == "BULLISH" else "sell"
        else:
            macd_sig = macd_cls = "neutral"; macd_badge = "hold"

        # recommendation
        bull = bear = 0
        if sma20_ok:
            if close > latest["sma_20"]: bull += 1
            else: bear += 1
        if not pd.isna(latest["rsi"]):
            if rsi < 40: bull += 1
            elif rsi > 60: bear += 1
        if not pd.isna(latest["macd"]):
            if latest["macd"] > latest["macd_signal"]: bull += 1
            else: bear += 1

        if bull >= 2:   rec, rec_cls, rec_text = "BUY",  "buy",  "Multiple bullish signals detected"
        elif bear >= 2: rec, rec_cls, rec_text = "SELL", "sell", "Multiple bearish signals detected"
        else:           rec, rec_cls, rec_text = "HOLD", "hold", "Mixed signals — wait for confirmation"

        # MA table rows
        ma_rows = ""
        for label, key in [("SMA 20","sma_20"),("SMA 50","sma_50"),("SMA 200","sma_200"),
                            ("EMA 20","ema_20"),("EMA 50","ema_50"),("EMA 200","ema_200")]:
            v   = latest[key]
            cls = ("positive" if close > v else "negative") if not pd.isna(v) else "neutral"
            direction = "Above" if cls == "positive" else ("Below" if cls == "negative" else "—")
            arrow = "▲" if cls == "positive" else ("▼" if cls == "negative" else "—")
            ma_rows += f"""
            <tr>
                <td>{label}</td>
                <td>{_fmt_val(v, self.formatter)}</td>
                <td class="{cls}">{arrow} {direction}</td>
            </tr>"""

        analysis_date = latest.name.strftime("%Y-%m-%d") if hasattr(latest.name, "strftime") else str(latest.name)

        macd_val      = f"{latest['macd']:.4f}"         if not pd.isna(latest['macd'])         else '—'
        macd_sig_val  = f"{latest['macd_signal']:.4f}"  if not pd.isna(latest['macd_signal'])  else '—'
        macd_hist_val = f"{latest['macd_hist']:.4f}"    if not pd.isna(latest['macd_hist'])     else '—'

        body = f"""
        <div class="header">
            <h1>Technical Signals — {symbol.replace('USDT','')}</h1>
            <h2>Analysis Date: {analysis_date} &nbsp;|&nbsp; {len(df)} days of data</h2>
        </div>

        <div class="section">
            <div class="grid">
                <div class="card">
                    <div class="metric-label">Current Price</div>
                    <div class="metric-value">{self.formatter.format_price(close)}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Trend</div>
                    <div class="metric-value {tcls}" style="font-size:20px">{trend}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Recommendation</div>
                    <div style="margin-top:8px">
                        <span class="badge {rec_cls}" style="font-size:15px;padding:7px 20px">{rec}</span>
                    </div>
                    <div class="metric-sub" style="margin-top:8px">{rec_text}</div>
                </div>
            </div>
        </div>

        <div class="section">
            <div class="grid">
                <div class="card">
                    <h3>Moving Averages</h3>
                    <table>
                        <thead><tr><th>Indicator</th><th>Value</th><th>Signal</th></tr></thead>
                        <tbody>{ma_rows}</tbody>
                    </table>
                </div>
                <div class="card">
                    <h3>RSI (14)</h3>
                    <div class="metric-value {rsi_cls}">{rsi:.2f}</div>
                    <div class="rsi-track">
                        <div class="rsi-fill" style="width:{min(rsi,100):.1f}%;background:{rsi_color}"></div>
                    </div>
                    <div class="rsi-markers"><span>0</span><span>30</span><span>70</span><span>100</span></div>
                    <div class="metric-sub {rsi_cls}" style="margin-top:10px;font-weight:600">{rsi_text}</div>

                    <h3 style="margin-top:24px">MACD</h3>
                    <table>
                        <thead><tr><th>Line</th><th>Value</th></tr></thead>
                        <tbody>
                            <tr><td>MACD</td><td>{macd_val}</td></tr>
                            <tr><td>Signal</td><td>{macd_sig_val}</td></tr>
                            <tr><td>Histogram</td>
                                <td class="{macd_cls}">{macd_hist_val}</td>
                            </tr>
                            <tr><td>Signal</td>
                                <td><span class="badge {macd_badge}">{macd_sig}</span></td>
                            </tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </div>"""

        return _wrap(f"Signals — {symbol}", body)

    # ------------------------------------------------------------------ #
    #  4. SAVE REPORTS
    # ------------------------------------------------------------------ #
    def save_html_reports(self, symbol: str = "BTCUSDT",
                          historical_folder: str = None) -> dict:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        coin = symbol.replace("USDT", "").lower()

        files = {
            f"market_summary_{ts}.html"    : self.generate_html_reports_summary(),
            f"portfolio_{ts}.html"         : self.generate_portofolio_html(),
            f"signals_{coin}_{ts}.html"    : self.generate_signals_html(symbol, historical_folder),
        }

        saved = {}
        for filename, html in files.items():
            path = os.path.join(self.REPORTS_DIR, filename)
            with open(path, "w", encoding="utf-8") as f:
                f.write(html)
            print(f"Saved: {path}")
            saved[filename] = path

        print(f"\nAll {len(saved)} reports saved to '{self.REPORTS_DIR}/' folder")
        return saved
