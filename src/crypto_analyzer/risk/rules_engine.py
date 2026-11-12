"""
Risk & discipline rules engine.

Turns the Config risk settings (max position size, stop loss, take profit,
daily loss limit, cash reserve, position count) from decoration into checks
that actually run before a trade and during portfolio health checks.
"""
import json
from datetime import date, datetime

from ..config.settings import Config


class RiskViolation:
    def __init__(self, level, message):
        self.level = level  # 'BLOCK' or 'WARN'
        self.message = message

    def __repr__(self):
        return f"[{self.level}] {self.message}"


class EquityTracker:
    """
    Records portfolio value over time so 'daily loss' can be measured against
    today's opening equity instead of all-time PnL.
    """
    def __init__(self, filepath='equity_curve.json'):
        self.filepath = filepath

    def record(self, total_value):
        history = self._load()
        history.append({'timestamp': datetime.now().isoformat(), 'total_value': total_value})
        self._save(history)
        return history

    def daily_pnl_pct(self, current_value):
        """
        % change of current_value vs the last snapshot recorded before today.
        Returns None if there is no prior-day baseline yet (e.g. first run of the day).
        """
        history = self._load()
        today = date.today().isoformat()
        prior = [h for h in history if h['timestamp'][:10] != today]
        if not prior:
            return None
        baseline = prior[-1]['total_value']
        if baseline == 0:
            return None
        return (current_value - baseline) / baseline * 100

    def _load(self):
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return []

    def _save(self, history):
        with open(self.filepath, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2, default=str)


class RiskRules:
    def __init__(self, portofolio_tracker, equity_tracker=None):
        self.portofolio = portofolio_tracker
        self.equity = equity_tracker or EquityTracker()

    def evaluate_trade(self, coin, transaction_type, amount, price, valuation=None):
        """
        Check a proposed trade against Config's risk rules.
        Returns a list of RiskViolation - callers should refuse to place
        the trade (or force an explicit override) when any are level 'BLOCK'.
        """
        violations = []
        if valuation is None:
            valuation = self.portofolio.get_current_valuation()

        trade_value = amount * price

        if transaction_type == 'BUY':
            total_value = trade_value + (valuation['total_value'] if valuation else 0)

            current_position_value = 0
            usdt_value = 0
            open_positions = set()
            if valuation:
                for pos in valuation['position']:
                    if pos['coin'] == coin:
                        current_position_value = pos['position_value']
                    if pos['coin'] == 'USDT':
                        usdt_value = pos['position_value']
                    elif pos['coin'] != coin:
                        open_positions.add(pos['coin'])

            projected_pct = (current_position_value + trade_value) / total_value if total_value > 0 else 0
            if projected_pct > Config.MAX_POSITION_SIZE:
                violations.append(RiskViolation(
                    'BLOCK',
                    f"{coin} would be {projected_pct * 100:.1f}% of the portfolio "
                    f"(max {Config.MAX_POSITION_SIZE * 100:.0f}%)"
                ))

            if coin != 'USDT':
                remaining_cash_pct = (usdt_value - trade_value) / total_value if total_value > 0 else 0
                if remaining_cash_pct < Config.MIN_CASH_RESERVE_PCT:
                    violations.append(RiskViolation(
                        'WARN',
                        f"This buy leaves cash reserve at {remaining_cash_pct * 100:.1f}% "
                        f"(target min {Config.MIN_CASH_RESERVE_PCT * 100:.0f}%)"
                    ))

                if len(open_positions) >= Config.MAX_OPEN_POSITIONS:
                    violations.append(RiskViolation(
                        'WARN',
                        f"Already holding {len(open_positions)} other positions "
                        f"(soft max {Config.MAX_OPEN_POSITIONS}) - {coin} adds a new one"
                    ))

            if valuation:
                daily_pnl = self.equity.daily_pnl_pct(valuation['total_value'])
                if daily_pnl is not None and daily_pnl <= -Config.MAX_DAILY_LOSS_PCT * 100:
                    violations.append(RiskViolation(
                        'BLOCK',
                        f"Circuit breaker: portfolio down {daily_pnl:.2f}% today "
                        f"(limit -{Config.MAX_DAILY_LOSS_PCT * 100:.0f}%) - no new buys until tomorrow"
                    ))

        elif transaction_type == 'SELL' and valuation:
            for pos in valuation['position']:
                if pos['coin'] == coin and amount > pos['amount']:
                    violations.append(RiskViolation(
                        'BLOCK',
                        f"Selling {amount} {coin} but only {pos['amount']} held"
                    ))

        return violations

    def check_portfolio_health(self, valuation):
        """
        Point-in-time health check: stop-loss / take-profit hits, overweight
        positions, and overall drawdown. Returns a list of alert strings.
        """
        alerts = []
        if not valuation:
            return alerts

        if valuation['total_pnl_pct'] < -15:
            alerts.append(f"PORTFOLIO DRAWDOWN: {valuation['total_pnl_pct']:.2f}%")

        stop_loss_pct = Config.STOP_LOSS_PCT * 100
        take_profit_pct = Config.TAKE_PROFIT_PCT * 100
        max_allocation = Config.MAX_POSITION_SIZE * 100

        for pos in valuation['position']:
            if pos['coin'] == 'USDT':
                continue
            if pos['pnl_pct'] <= -stop_loss_pct:
                alerts.append(f"STOP-LOSS HIT: {pos['coin']} at {pos['pnl_pct']:.2f}% (limit -{stop_loss_pct:.0f}%)")
            if pos['pnl_pct'] >= take_profit_pct:
                alerts.append(f"TAKE-PROFIT HIT: {pos['coin']} at {pos['pnl_pct']:.2f}% (target +{take_profit_pct:.0f}%)")
            if pos['allocation_pct'] > max_allocation:
                alerts.append(f"OVERWEIGHT: {pos['coin']} at {pos['allocation_pct']:.1f}% (max {max_allocation:.0f}%)")

        return alerts

    @staticmethod
    def position_size(entry_price, stop_price, risk_amount):
        """
        Size a position by how much you're willing to lose, not by gut feeling.
        risk_amount: dollars you accept losing if the stop is hit.
        Returns units to buy so that (entry - stop) * units == risk_amount.
        """
        per_unit_risk = abs(entry_price - stop_price)
        if per_unit_risk == 0:
            return 0
        return risk_amount / per_unit_risk
