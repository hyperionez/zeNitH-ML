"""
Backtests the exact combined SMA/RSI/MACD signal logic used by
ReportGenerator.generate_technical_signals against historical daily closes,
so "BUY - multiple bullish signals detected" has evidence behind it instead
of just looking plausible.
"""
import pandas as pd
from .indicators import TechnicalIndicators


def _signal_for_row(row):
    bull = bear = 0
    if not pd.isna(row['sma_20']):
        if row['close'] > row['sma_20']:
            bull += 1
        else:
            bear += 1
    if not pd.isna(row['rsi']):
        if row['rsi'] < 40:
            bull += 1
        elif row['rsi'] > 60:
            bear += 1
    if not pd.isna(row['macd']) and not pd.isna(row['macd_signal']):
        if row['macd'] > row['macd_signal']:
            bull += 1
        else:
            bear += 1

    if bull >= 2:
        return 'BUY'
    elif bear >= 2:
        return 'SELL'
    return 'HOLD'


def run_backtest(csv_path, initial_capital=10000, fee_pct=0.001):
    """
    Long-only, fully-in-or-fully-out backtest:
      BUY signal while flat  -> put all capital into the asset
      SELL signal while held -> exit entirely to cash
      HOLD                   -> no action
    fee_pct is charged on every buy and sell to approximate exchange fees.

    Sinyal dieksekusi di bar BERIKUTNYA setelah sinyal terbentuk, bukan di bar
    yang sama, supaya hasilnya bisa dicapai di dunia nyata.
    """
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df.set_index('timestamp', inplace=True)

    ind = TechnicalIndicators()
    df['sma_20'] = ind.calculate_sma(df['close'], 20)
    df['rsi'] = ind.calculate_rsi(df['close'])
    df['macd'], df['macd_signal'], _ = ind.calculate_macd(df['close'])

    # Sinyal bar t baru bisa dieksekusi di bar t+1: harga close hari ini belum
    # diketahui saat hari ini masih berjalan. Tanpa geser 1 bar, backtest
    # "membeli" memakai angka yang belum terlihat - di data BTC kita itu
    # melebihkan hasil dari +5.30% jadi +8.65%.
    df['signal'] = df.apply(_signal_for_row, axis=1).shift(1)

    cash = initial_capital
    coin_amount = 0.0
    in_position = False
    trades = []
    equity_points = []

    for ts, row in df.iterrows():
        price = row['close']
        signal = row['signal']

        if signal == 'BUY' and not in_position:
            coin_amount = (cash * (1 - fee_pct)) / price
            cash = 0.0
            in_position = True
            trades.append({'date': ts, 'type': 'BUY', 'price': price})
        elif signal == 'SELL' and in_position:
            cash = coin_amount * price * (1 - fee_pct)
            coin_amount = 0.0
            in_position = False
            trades.append({'date': ts, 'type': 'SELL', 'price': price})

        equity_points.append(cash + coin_amount * price)

    equity_series = pd.Series(equity_points, index=df.index)
    final_equity = equity_series.iloc[-1]

    buy_hold_equity = initial_capital * (df['close'].iloc[-1] / df['close'].iloc[0])

    running_max = equity_series.cummax()
    drawdown = (equity_series - running_max) / running_max
    max_drawdown_pct = drawdown.min() * 100

    completed_returns = []
    for i in range(len(trades) - 1):
        if trades[i]['type'] == 'BUY' and trades[i + 1]['type'] == 'SELL':
            completed_returns.append((trades[i + 1]['price'] - trades[i]['price']) / trades[i]['price'])

    wins = [r for r in completed_returns if r > 0]
    win_rate_pct = (len(wins) / len(completed_returns) * 100) if completed_returns else 0.0

    return {
        'start_date': df.index[0],
        'end_date': df.index[-1],
        'num_days': len(df),
        'initial_capital': initial_capital,
        'final_equity': final_equity,
        'strategy_return_pct': (final_equity / initial_capital - 1) * 100,
        'buy_hold_return_pct': (buy_hold_equity / initial_capital - 1) * 100,
        'max_drawdown_pct': max_drawdown_pct,
        'num_trades': len(trades),
        'num_round_trips': len(completed_returns),
        'win_rate_pct': win_rate_pct,
        'trades': trades,
        'equity_curve': equity_series,
    }


def format_backtest_report(result, symbol):
    lines = ["=" * 60, f"BACKTEST - {symbol}",
             f"{result['start_date'].date()} to {result['end_date'].date()} ({result['num_days']} days)",
             "=" * 60]
    lines.append(f"Strategy return  : {result['strategy_return_pct']:+.2f}%")
    lines.append(f"Buy & hold return: {result['buy_hold_return_pct']:+.2f}%")
    lines.append(f"Max drawdown     : {result['max_drawdown_pct']:.2f}%")
    lines.append(f"Trades (signals) : {result['num_trades']}  |  Round trips: {result['num_round_trips']}")
    lines.append(f"Win rate         : {result['win_rate_pct']:.1f}%")

    edge = result['strategy_return_pct'] - result['buy_hold_return_pct']
    lines.append("")
    if edge > 0:
        lines.append(f"Strategy BEAT buy & hold by {edge:.2f} points over this window.")
    else:
        lines.append(f"Strategy UNDERPERFORMED buy & hold by {abs(edge):.2f} points over this window.")
    lines.append("=" * 60)
    return "\n".join(lines)
