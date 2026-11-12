"""
Rebalancing plan generator - turns risk-rule violations into concrete trim
suggestions (coin amount and USD). This only produces a recommendation:
nothing here places or records a trade. Execute manually on your exchange,
then log the fill with CryptoTradingSystem.disciplined_trade().
"""
from ..config.settings import Config


def build_rebalance_plan(valuation, target_buffer_pct=0.20, take_profit_trim_fraction=0.5):
    """
    target_buffer_pct: trim overweight positions back to this fraction of the
        portfolio (not all the way down to MAX_POSITION_SIZE) so a small
        market move doesn't immediately re-trigger the rule.
    take_profit_trim_fraction: fraction of a position to trim when its
        take-profit target is hit (classic "trim the winner, let the rest ride").
    """
    if not valuation:
        return "No portfolio data available."

    max_alloc = Config.MAX_POSITION_SIZE * 100
    stop_loss_pct = Config.STOP_LOSS_PCT * 100
    take_profit_pct = Config.TAKE_PROFIT_PCT * 100

    actions = []
    for pos in sorted(valuation['position'], key=lambda p: p['allocation_pct'], reverse=True):
        coin = pos['coin']
        if coin == 'USDT' or pos['position_value'] <= 0:
            continue

        reasons = []
        trim_usd = 0

        if pos['allocation_pct'] > max_alloc:
            target_value = target_buffer_pct * valuation['total_value']
            trim_usd = max(trim_usd, pos['position_value'] - target_value)
            reasons.append(f"overweight at {pos['allocation_pct']:.1f}% (max {max_alloc:.0f}%) "
                            f"-> trim to ~{target_buffer_pct * 100:.0f}%")

        if pos['pnl_pct'] <= -stop_loss_pct:
            reasons.append(f"stop-loss breached ({pos['pnl_pct']:.1f}% vs -{stop_loss_pct:.0f}% limit) "
                            f"-> full exit recommended")
            trim_usd = max(trim_usd, pos['position_value'])

        if pos['pnl_pct'] >= take_profit_pct:
            reasons.append(f"take-profit target hit ({pos['pnl_pct']:+.1f}% vs +{take_profit_pct:.0f}% target) "
                            f"-> trim {take_profit_trim_fraction * 100:.0f}% of position")
            trim_usd = max(trim_usd, pos['position_value'] * take_profit_trim_fraction)

        if reasons:
            trim_usd = min(trim_usd, pos['position_value'])
            trim_amount = trim_usd / pos['current_price'] if pos['current_price'] > 0 else 0
            actions.append({
                'coin': coin,
                'reasons': reasons,
                'trim_usd': trim_usd,
                'trim_amount': trim_amount,
                'current_price': pos['current_price'],
                'remaining_usd': pos['position_value'] - trim_usd,
            })

    if not actions:
        return "No rebalancing needed - all positions within risk limits."

    lines = ["=" * 70, "REBALANCING PLAN (recommendation only - nothing executed)", "=" * 70]
    for a in actions:
        lines.append(f"\n{a['coin']}: SELL ~{a['trim_amount']:.6f} (~${a['trim_usd']:,.2f}) "
                      f"@ ~${a['current_price']:,.4f}  ->  leaves ~${a['remaining_usd']:,.2f} in {a['coin']}")
        for r in a['reasons']:
            lines.append(f"   - {r}")

    total_trim = sum(a['trim_usd'] for a in actions)
    lines.append(f"\nTotal proceeds if all trims executed: ~${total_trim:,.2f}")
    lines.append("\nAfter executing each fill on your exchange, log it with:")
    lines.append("  system.disciplined_trade(coin, 'SELL', amount, fill_price, thesis, invalidation)")
    lines.append("=" * 70)
    return "\n".join(lines)
