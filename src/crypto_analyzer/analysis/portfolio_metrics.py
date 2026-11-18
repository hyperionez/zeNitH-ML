"""
Metrik risiko & kinerja ala fund manager untuk portofolio yang SEDANG dipegang:
Sharpe, Sortino, Calmar, max drawdown, VaR/CVaR, beta & alpha vs BTC,
information ratio, kontribusi risiko per posisi, dan konsentrasi.

Cara kerjanya: bobot portofolio SAAT INI diterapkan ke harga harian historis
(lookback_days terakhir). Jadi ini menjawab "seberapa berisiko komposisi yang
saya pegang sekarang, dan bagaimana kelakuannya kalau sudah dipegang selama
periode itu" - analisis ex-ante yang dipakai desk risiko.

Ini BUKAN track record. Track record (Sharpe dari hasil trading sungguhan)
butuh nilai portofolio harian plus catatan setoran/tarikan, dan riwayat di
portofolio.json tidak bisa memberi itu: sebagian besar transaksi dimasukkan pada menit
yang sama saat backfill, dan equity_curve.json baru berisi satu titik.

Pemakaian:
    from crypto_analyzer.analysis.portfolio_metrics import analyze_portfolio, format_risk_report
    report = analyze_portfolio(tracker)
    print(format_risk_report(report))
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from ..config.settings import Config
from ..data.fetcher import BinanceFetcher
from . import returns

PERIODS_PER_YEAR = 365          # crypto diperdagangkan setiap hari
VARIANCE_FLOOR_RATIO = 1e-12
COINGECKO_CHART_API = 'https://api.coingecko.com/api/v3/coins/{id}/market_chart'


# ------------------------------------------------------------------ #
#  Data harga historis
# ------------------------------------------------------------------ #
def _today_utc():
    return datetime.now(timezone.utc).date()


def _binance_closes(coin, days, fetcher):
    data = fetcher._get('/api/v3/klines',
                        params={'symbol': f'{coin}USDT', 'interval': '1d',
                                'limit': min(days + 1, 1000)},
                        label=f'klines {coin}USDT')
    if not data:
        return None
    # Kline Binance diberi tanggal menurut jam BUKA (00:00 UTC), close-nya
    # adalah harga akhir hari itu.
    s = pd.Series({pd.Timestamp(k[0], unit='ms').normalize(): float(k[4]) for k in data})
    return s


def _coingecko_closes(coin, days):
    cg_id = Config.COINGECKO_IDS.get(coin)
    if not cg_id:
        return None
    try:
        resp = requests.get(COINGECKO_CHART_API.format(id=cg_id),
                            params={'vs_currency': 'usd', 'days': days, 'interval': 'daily'},
                            timeout=Config.REQUEST_TIMEOUT)
        resp.raise_for_status()
        points = resp.json().get('prices') or []
    except Exception as e:
        print(f'CoinGecko history gagal untuk {coin}: {e}')
        return None
    if not points:
        return None
    # Titik CoinGecko jam 00:00 UTC hari D+1 = close hari D, jadi geser mundur
    # sehari supaya sejajar dengan kline Binance. Titik terakhir adalah harga
    # "sekarang" dan bisa jatuh di tanggal yang sama - ambil yang pertama.
    s = pd.Series([p[1] for p in points],
                  index=[pd.Timestamp(p[0], unit='ms').normalize() - pd.Timedelta(days=1)
                         for p in points])
    return s.groupby(level=0).first()


def fetch_daily_closes(coins, days, fetcher=None):
    """
    Harga close harian (USD) untuk tiap coin, urutan sumber sama dengan
    valuasi live: Binance dulu, CoinGecko untuk COINGECKO_PREFERRED atau
    kalau Binance tidak punya pair-nya.

    Candle hari ini dibuang karena belum selesai - return harian parsial
    membuat volatilitas terlihat lebih kecil dari sebenarnya.

    Returns:
        (DataFrame close per coin, list coin yang tidak dapat history)
    """
    fetcher = fetcher or BinanceFetcher()
    today = pd.Timestamp(_today_utc())
    series, missing = {}, []
    for coin in coins:
        s = None
        if coin not in Config.COINGECKO_PREFERRED:
            s = _binance_closes(coin, days, fetcher)
        if s is None or s.empty:
            s = _coingecko_closes(coin, days)
        if s is None or s.empty:
            missing.append(coin)
            continue
        series[coin] = s[s.index < today].tail(days)
    return pd.DataFrame(series).sort_index(), missing


# ------------------------------------------------------------------ #
#  Matematika - fungsi murni, tanpa jaringan
# ------------------------------------------------------------------ #
def portfolio_returns(asset_returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Return harian portofolio dengan bobot konstan (rebalance harian)."""
    w = weights.reindex(asset_returns.columns).fillna(0)
    return asset_returns @ w


def _equity(r: pd.Series) -> pd.Series:
    # Mulai dari 1.0 sebelum hari pertama, supaya drawdown di hari pertama
    # ikut terhitung.
    return pd.concat([pd.Series([1.0]), (1 + r).cumprod()], ignore_index=True)


def risk_metrics(r: pd.Series, benchmark: pd.Series = None,
                 risk_free_rate: float = 0.0) -> dict:
    """
    Metrik kinerja & risiko dari deret return harian.

    risk_free_rate tahunan (mis. 0.04 = yield T-bill 4%). Sharpe/Sortino/alpha
    diukur sebagai kelebihan di atas angka ini - kalau portofolio tidak bisa
    mengalahkan T-bill, risikonya tidak terbayar.
    """
    n = len(r)
    rf_d = risk_free_rate / PERIODS_PER_YEAR
    excess = r - rf_d
    equity = _equity(r)

    total_return = equity.iloc[-1] - 1
    ann_return = equity.iloc[-1] ** (PERIODS_PER_YEAR / n) - 1 if n and equity.iloc[-1] > 0 else np.nan
    ann_vol = r.std() * np.sqrt(PERIODS_PER_YEAR)
    mdd = returns.max_drawdown_pct(equity) / 100

    # Sortino hanya menghukum hari yang di bawah target (rf), bukan volatilitas
    # naik - lebih adil untuk aset yang return-nya miring ke atas.
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    var_cut = r.quantile(0.05)

    m = {
        'days' : n,
        'total_return' : total_return,
        'ann_return' : ann_return,
        'ann_volatility' : ann_vol,
        'sharpe' : returns.sharpe_ratio(equity, risk_free_rate, PERIODS_PER_YEAR),
        'sortino' : excess.mean() / downside * np.sqrt(PERIODS_PER_YEAR) if downside > 0 else np.nan,
        'max_drawdown' : mdd,
        'calmar' : ann_return / abs(mdd) if mdd < 0 else np.nan,
        # VaR/CVaR historis 95%, 1 hari, dinyatakan sebagai angka rugi positif.
        'var_95' : -var_cut,
        'cvar_95' : -r[r <= var_cut].mean(),
        'best_day' : r.max(),
        'worst_day' : r.min(),
        'pct_positive_days' : (r > 0).mean(),
    }

    if benchmark is not None:
        b = benchmark.reindex(r.index)
        b_excess = b - rf_d
        beta = r.cov(b) / b.var() if b.var() > 0 else np.nan
        active = r - b
        te = active.std() * np.sqrt(PERIODS_PER_YEAR)
        m.update({
            'beta' : beta,
            'correlation' : r.corr(b),
            # Alpha Jensen: return di atas yang "seharusnya" didapat dari
            # eksposur beta ke benchmark.
            'alpha' : (excess.mean() - beta * b_excess.mean()) * PERIODS_PER_YEAR,
            'tracking_error' : te,
            'information_ratio' : active.mean() * PERIODS_PER_YEAR / te if te > 0 else np.nan,
            'treynor' : (ann_return - risk_free_rate) / beta if beta and beta > 0 else np.nan,
        })
    return m


def _portfolio_variance_is_negligible(asset_returns: pd.DataFrame, w: pd.Series,
                                      portfolio_variance: float) -> bool:
    """Varians dianggap nol kalau <= VARIANCE_FLOOR_RATIO x (sum |w| x volatilitas aset)^2."""
    undiversified_volatility = float((w.abs() * asset_returns.std()).sum())
    return portfolio_variance <= VARIANCE_FLOOR_RATIO * undiversified_volatility ** 2


def risk_contributions(asset_returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """
    Porsi tiap posisi terhadap TOTAL risiko (varians) portofolio; jumlahnya 1.

    Inilah alasan bobot modal saja tidak cukup: coin 8% dengan volatilitas
    tinggi bisa menyumbang 20% risiko, sementara kas 10% menyumbang 0%.
    """
    w = weights.reindex(asset_returns.columns).fillna(0)
    cov = asset_returns.cov()
    port_var = float(w @ cov @ w)
    if _portfolio_variance_is_negligible(asset_returns, w, port_var):
        return pd.Series(0.0, index=w.index)
    return w * (cov @ w) / port_var


def concentration(weights: pd.Series) -> dict:
    w = weights[weights > 0]
    hhi = float((w ** 2).sum())
    return {
        'hhi' : hhi,
        # 1/HHI: portofolio ini setara dengan berapa posisi berbobot sama.
        'effective_positions' : 1 / hhi if hhi > 0 else 0,
        'largest_weight' : float(w.max()) if len(w) else 0,
    }


def diversification_ratio(asset_returns: pd.DataFrame, weights: pd.Series) -> float:
    """Rata-rata tertimbang volatilitas aset / volatilitas portofolio. 1 = tidak terdiversifikasi."""
    w = weights.reindex(asset_returns.columns).fillna(0)
    port_vol = portfolio_returns(asset_returns, w).std()
    if _portfolio_variance_is_negligible(asset_returns, w, port_vol ** 2):
        return np.nan
    return float((w * asset_returns.std()).sum() / port_vol)


# ------------------------------------------------------------------ #
#  Orkestrasi
# ------------------------------------------------------------------ #
def analyze_portfolio(tracker, valuation=None, lookback_days=180, risk_free_rate=0.04,
                      benchmark='BTC', min_history=60, fetcher=None, closes=None):
    """
    Args:
        tracker        : PortofolioTracker
        valuation      : hasil tracker.get_current_valuation() (diambil kalau None)
        lookback_days  : panjang window historis
        risk_free_rate : tahunan, default 4% (kisaran yield T-bill AS)
        benchmark      : coin pembanding untuk beta/alpha
        min_history    : coin dengan data kurang dari ini dikeluarkan dari
                         analisis (coin baru listing akan memendekkan window
                         semua coin lain kalau dipaksa ikut)
        closes         : DataFrame harga siap pakai (untuk test / data cache)
    """
    valuation = valuation or tracker.get_current_valuation()
    if not valuation or valuation['total_value'] <= 0:
        return None

    cash = tracker.CASH_SYMBOL
    total_value = valuation['total_value']
    positions = {p['coin']: p for p in valuation['position']}
    weights = pd.Series({c: p['position_value'] / total_value for c, p in positions.items()})
    # Sisa debu dari posisi yang sudah dijual (< 0.1%) tidak layak satu
    # request API per coin dan tidak menggeser angka apa pun.
    dust = weights[weights < 0.001].index.tolist()
    weights = weights.drop(dust)

    coins = [c for c in weights.index if c != cash]
    if closes is None:
        closes, no_data = fetch_daily_closes(list(dict.fromkeys(coins + [benchmark])),
                                             lookback_days, fetcher)
    else:
        no_data = [c for c in coins + [benchmark] if c not in closes.columns]

    short = [c for c in closes.columns if closes[c].count() < min_history]
    excluded = sorted(set(no_data + short) - {benchmark})
    usable = [c for c in coins if c not in excluded]
    if benchmark in no_data or benchmark in short:
        print(f'Benchmark {benchmark} tidak punya history cukup - metrik vs benchmark dilewati.')
        benchmark = None

    cols = usable + ([benchmark] if benchmark and benchmark not in usable else [])
    asset_returns = closes[cols].dropna().pct_change().dropna()
    if cash in weights.index:
        asset_returns[cash] = 0.0       # kas: tidak naik, tidak turun

    # Posisi tanpa data dikeluarkan, bobot sisanya dinormalisasi ulang supaya
    # tetap berjumlah 100%. Cakupan dilaporkan supaya jelas seberapa besar
    # bagian portofolio yang benar-benar terukur.
    covered = weights[[c for c in weights.index if c in usable or c == cash]]
    coverage = covered.sum()
    w = covered / coverage

    port_r = portfolio_returns(asset_returns, w)
    bench_r = asset_returns[benchmark] if benchmark else None
    rc = risk_contributions(asset_returns[w.index], w)

    per_asset = []
    for coin in w.sort_values(ascending=False).index:
        r = asset_returns[coin]
        is_cash = coin == cash
        per_asset.append({
            'coin' : coin,
            'allocation_pct' : positions[coin]['allocation_pct'],
            'cost_allocation_pct' : positions[coin].get('cost_allocation_pct'),
            'risk_contribution_pct' : rc[coin] * 100,
            'ann_volatility' : r.std() * np.sqrt(PERIODS_PER_YEAR),
            'beta' : (r.cov(bench_r) / bench_r.var()) if bench_r is not None and not is_cash else np.nan,
            'max_drawdown' : returns.max_drawdown_pct(_equity(r)) / 100,
        })

    corr = asset_returns[[c for c in usable]].corr()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()

    return {
        'window_start' : asset_returns.index.min(),
        'window_end' : asset_returns.index.max(),
        'lookback_days' : lookback_days,
        'risk_free_rate' : risk_free_rate,
        'benchmark' : benchmark,
        'total_value' : total_value,
        'coverage' : coverage,
        'excluded' : excluded,
        'dust_skipped' : len(dust),
        'portfolio' : risk_metrics(port_r, bench_r, risk_free_rate),
        'benchmark_metrics' : risk_metrics(bench_r, None, risk_free_rate) if bench_r is not None else None,
        'concentration' : concentration(w),
        'diversification_ratio' : diversification_ratio(asset_returns[w.index], w),
        'avg_correlation' : float(pairs.mean()) if len(pairs) else np.nan,
        'top_correlated' : pairs.sort_values(ascending=False).head(3),
        'per_asset' : per_asset,
        'correlation_matrix' : corr,
        'portfolio_returns' : port_r,
    }


# ------------------------------------------------------------------ #
#  Tampilan
# ------------------------------------------------------------------ #
def _pct(v, signed=True):
    if v is None or pd.isna(v):
        return 'n/a'
    return f'{v * 100:+.2f}%' if signed else f'{v * 100:.2f}%'


def _num(v):
    return 'n/a' if v is None or pd.isna(v) else f'{v:.2f}'


def format_risk_report(report) -> str:
    if not report:
        return 'Tidak ada data portofolio untuk dianalisis.'

    p, b = report['portfolio'], report['benchmark_metrics']
    bname = report['benchmark'] or '-'
    tv = report['total_value']
    W = 92
    L = []
    L.append('=' * W)
    L.append(f"RISK & PERFORMANCE - bobot SAAT INI pada {report['portfolio']['days']} hari terakhir")
    L.append('=' * W)
    L.append(f" Window   : {report['window_start']:%Y-%m-%d} s/d {report['window_end']:%Y-%m-%d}"
             f" | risk-free {report['risk_free_rate'] * 100:.1f}%/thn | benchmark {bname}")
    L.append(f" Cakupan  : {report['coverage'] * 100:.1f}% nilai portofolio terukur")
    if report['excluded']:
        L.append(f"            tidak terukur (history kurang/tidak ada): {', '.join(report['excluded'])}")
    L.append(' Catatan  : simulasi komposisi sekarang di harga historis, BUKAN track record trading.')

    def row(label, key, fmt, hint=''):
        bv = fmt(b[key]) if b and key in b else ''
        L.append(f" {label:<26}{fmt(p[key]):>12}{bv:>12}   {hint}")

    L.append('')
    L.append(f" {'KINERJA':<26}{'Portofolio':>12}{bname:>12}")
    L.append(' ' + '-' * (W - 1))
    row('Return (window)', 'total_return', _pct)
    row('Return tahunan (CAGR)', 'ann_return', _pct, 'window pendek -> angka tahunan sangat liar')
    row('Volatilitas tahunan', 'ann_volatility', lambda v: _pct(v, False))
    row('Sharpe ratio', 'sharpe', _num, 'return per unit risiko; >1 bagus, <0 kalah dari T-bill')
    row('Sortino ratio', 'sortino', _num, 'seperti Sharpe, hanya menghitung volatilitas turun')
    row('Max drawdown', 'max_drawdown', _pct, 'penurunan terdalam dari puncak')
    row('Calmar ratio', 'calmar', _num, 'CAGR / |max drawdown|')
    row('Hari positif', 'pct_positive_days', lambda v: _pct(v, False))

    L.append('')
    L.append(' RISIKO HARIAN (95%, historis)')
    L.append(' ' + '-' * (W - 1))
    L.append(f" {'VaR 1 hari':<26}{_pct(-p['var_95']):>12}  (${p['var_95'] * tv:,.2f})"
             f"   1 dari 20 hari, rugi lebih dari ini")
    L.append(f" {'CVaR / Expected Shortfall':<26}{_pct(-p['cvar_95']):>12}  (${p['cvar_95'] * tv:,.2f})"
             f"   rata-rata rugi di hari-hari terburuk itu")
    L.append(f" {'Hari terburuk / terbaik':<26}{_pct(p['worst_day']):>12} / {_pct(p['best_day'])}")

    if report['benchmark']:
        L.append('')
        L.append(f" VS BENCHMARK ({bname})")
        L.append(' ' + '-' * (W - 1))
        L.append(f" {'Beta':<26}{_num(p['beta']):>12}   BTC turun 10% -> portofolio ~{_pct(-0.1 * p['beta'])}")
        L.append(f" {'Korelasi':<26}{_num(p['correlation']):>12}")
        L.append(f" {'Alpha (Jensen, tahunan)':<26}{_pct(p['alpha']):>12}   return di luar yang dijelaskan beta")
        L.append(f" {'Tracking error':<26}{_pct(p['tracking_error'], False):>12}")
        L.append(f" {'Information ratio':<26}{_num(p['information_ratio']):>12}   >0 = mengalahkan {bname} per unit deviasi")
        L.append(f" {'Treynor ratio':<26}{_pct(p['treynor']):>12}   excess return per unit beta")

    c = report['concentration']
    L.append('')
    L.append(' KONSENTRASI & DIVERSIFIKASI')
    L.append(' ' + '-' * (W - 1))
    L.append(f" {'HHI':<26}{c['hhi']:>12.3f}   >0.25 = sangat terkonsentrasi")
    L.append(f" {'Jumlah posisi efektif':<26}{c['effective_positions']:>12.1f}   setara N posisi berbobot sama")
    L.append(f" {'Diversification ratio':<26}{_num(report['diversification_ratio']):>12}   1.0 = tidak ada manfaat diversifikasi")
    L.append(f" {'Korelasi rata-rata coin':<26}{_num(report['avg_correlation']):>12}")
    if len(report['top_correlated']):
        top = ', '.join(f'{a}-{b_} {v:.2f}' for (a, b_), v in report['top_correlated'].items())
        L.append(f" {'Pasangan paling mirip':<26}{'':>12}   {top}")

    L.append('')
    L.append(f" {'Coin':<10}{'Alloc Nilai':>12}{'Alloc Modal':>12}{'Porsi Risiko':>14}"
             f"{'Vol thn':>10}{'Beta':>8}{'Max DD':>10}")
    L.append(' ' + '-' * (W - 1))
    for a in report['per_asset']:
        cost = a['cost_allocation_pct']
        L.append(f" {a['coin']:<10}{a['allocation_pct']:>11.1f}%"
                 f"{(f'{cost:.1f}%' if cost is not None else 'n/a'):>12}"
                 f"{a['risk_contribution_pct']:>13.1f}%"
                 f"{_pct(a['ann_volatility'], False):>10}"
                 f"{_num(a['beta']):>8}"
                 f"{_pct(a['max_drawdown']):>10}")
    L.append(' ' + '-' * (W - 1))
    L.append(' Porsi Risiko = bagian posisi ini dari total varians portofolio. Kalau jauh di atas')
    L.append(' Alloc Nilai, posisi itu menyumbang risiko lebih besar dari ukurannya.')
    L.append('=' * W)
    return '\n'.join(L)
