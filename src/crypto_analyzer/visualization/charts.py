"""
Equity-curve and allocation charts, rendered to base64 PNGs so they can be
dropped straight into an <img> tag in the HTML reports without writing
separate image files to manage.
"""
import base64
import json
from io import BytesIO

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_DARK_BG = '#0d1117'
_CARD_BG = '#161b22'
_TEXT = '#e6edf3'
_GRID = '#21262d'
_POSITIVE = '#3fb950'
_NEGATIVE = '#f85149'
_PALETTE = ['#58a6ff', '#3fb950', '#d29922', '#f85149', '#a371f7', '#39c5cf', '#f778ba', '#8b949e']


def _fig_to_base64(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=140, bbox_inches='tight', facecolor=_DARK_BG)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('ascii')


def _style_axes(ax):
    ax.set_facecolor(_CARD_BG)
    ax.tick_params(colors=_TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(_GRID)
    ax.grid(True, color=_GRID, linewidth=0.6, alpha=0.6)
    ax.xaxis.label.set_color(_TEXT)
    ax.yaxis.label.set_color(_TEXT)
    ax.title.set_color(_TEXT)


def equity_curve_base64(equity_curve_path='equity_curve.json') -> str:
    """Returns a base64 PNG of portfolio value over time, or '' if there's not enough history yet."""
    try:
        with open(equity_curve_path, 'r', encoding='utf-8') as f:
            history = json.load(f)
    except FileNotFoundError:
        return ''

    if len(history) < 2:
        return ''

    timestamps = [h['timestamp'] for h in history]
    values = [h['total_value'] for h in history]

    fig, ax = plt.subplots(figsize=(9, 3.5))
    color = _POSITIVE if values[-1] >= values[0] else _NEGATIVE
    ax.plot(range(len(values)), values, color=color, linewidth=1.8)
    ax.fill_between(range(len(values)), values, min(values), color=color, alpha=0.12)
    _style_axes(ax)
    ax.set_title('Portfolio Equity Curve')
    ax.set_ylabel('USD')
    step = max(1, len(timestamps) // 6)
    ax.set_xticks(range(0, len(timestamps), step))
    ax.set_xticklabels([timestamps[i][:10] for i in range(0, len(timestamps), step)], rotation=20, ha='right')
    fig.tight_layout()
    return _fig_to_base64(fig)


def allocation_pie_base64(valuation) -> str:
    """Returns a base64 PNG allocation pie chart for the given valuation dict, or '' if empty."""
    if not valuation or not valuation.get('position'):
        return ''

    positions = [p for p in valuation['position'] if p['position_value'] > 0]
    if not positions:
        return ''

    labels = [p['coin'] for p in positions]
    sizes = [p['position_value'] for p in positions]

    fig, ax = plt.subplots(figsize=(5, 5))
    wedges, _texts, autotexts = ax.pie(
        sizes, labels=labels, autopct='%1.1f%%', startangle=90,
        colors=_PALETTE[:len(sizes)] if len(sizes) <= len(_PALETTE) else None,
        textprops={'color': _TEXT, 'fontsize': 9},
        wedgeprops={'edgecolor': _DARK_BG, 'linewidth': 1.5},
    )
    for t in autotexts:
        t.set_color(_DARK_BG)
        t.set_fontweight('bold')
    ax.set_title('Portfolio Allocation', color=_TEXT)
    fig.patch.set_facecolor(_DARK_BG)
    fig.tight_layout()
    return _fig_to_base64(fig)


def img_tag(base64_png: str, alt: str = '') -> str:
    if not base64_png:
        return f"<p style='color:#8b949e'>Not enough data yet for {alt or 'this chart'}.</p>"
    return f'<img src="data:image/png;base64,{base64_png}" alt="{alt}" style="max-width:100%;border-radius:8px;" />'
