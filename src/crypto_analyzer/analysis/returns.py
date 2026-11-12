"""
Performance analytics for a price series - Sharpe ratio, max drawdown, CAGR,
win rate. Feed it a per-asset historical close series or the whole-portfolio
equity curve from crypto_analyzer.risk.rules_engine.EquityTracker.
"""
import numpy as np
import pandas as pd


def daily_returns(price_series: pd.Series) -> pd.Series:
    return price_series.pct_change().dropna()


def sharpe_ratio(price_series: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 365) -> float:
    r = daily_returns(price_series)
    if len(r) == 0 or r.std() == 0:
        return 0.0
    excess = r - risk_free_rate / periods_per_year
    return float((excess.mean() / r.std()) * np.sqrt(periods_per_year))


def max_drawdown_pct(price_series: pd.Series) -> float:
    if len(price_series) == 0:
        return 0.0
    running_max = price_series.cummax()
    drawdown = (price_series - running_max) / running_max
    return float(drawdown.min() * 100)


def cagr_pct(price_series: pd.Series, periods_per_year: int = 365) -> float:
    if len(price_series) < 2:
        return 0.0
    total_return = price_series.iloc[-1] / price_series.iloc[0]
    years = len(price_series) / periods_per_year
    if years <= 0 or total_return <= 0:
        return 0.0
    return float((total_return ** (1 / years) - 1) * 100)


def win_rate_pct(price_series: pd.Series) -> float:
    r = daily_returns(price_series)
    if len(r) == 0:
        return 0.0
    return float((r > 0).sum() / len(r) * 100)


def performance_summary(price_series: pd.Series, label: str = 'Asset') -> dict:
    return {
        'label': label,
        'total_return_pct': float((price_series.iloc[-1] / price_series.iloc[0] - 1) * 100) if len(price_series) > 1 else 0.0,
        'cagr_pct': cagr_pct(price_series),
        'sharpe_ratio': sharpe_ratio(price_series),
        'max_drawdown_pct': max_drawdown_pct(price_series),
        'win_rate_pct': win_rate_pct(price_series),
    }


def format_performance_report(summary: dict) -> str:
    lines = ["=" * 50, f"PERFORMANCE - {summary['label']}", "=" * 50]
    lines.append(f"Total return   : {summary['total_return_pct']:+.2f}%")
    lines.append(f"CAGR           : {summary['cagr_pct']:+.2f}%")
    lines.append(f"Sharpe ratio   : {summary['sharpe_ratio']:.2f}")
    lines.append(f"Max drawdown   : {summary['max_drawdown_pct']:.2f}%")
    lines.append(f"Win rate (days): {summary['win_rate_pct']:.1f}%")
    lines.append("=" * 50)
    return "\n".join(lines)
