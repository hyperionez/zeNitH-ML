"""
Trade journal - forces every trade to have a written thesis and invalidation
point on record, and keeps a permanent, append-only history for review.
"""
import json
from datetime import datetime


class TradeJournal:
    def __init__(self, filepath='trade_journal.json'):
        self.filepath = filepath

    def log_entry(self, coin, transaction_type, amount, price, thesis,
                  invalidation, risk_dollars=None, violations=None):
        entries = self._load()
        entries.append({
            'timestamp': datetime.now().isoformat(),
            'coin': coin,
            'type': transaction_type,
            'amount': amount,
            'price': price,
            'thesis': thesis,
            'invalidation': invalidation,
            'risk_dollars': risk_dollars,
            'violations': [str(v) for v in (violations or [])],
        })
        self._save(entries)
        return entries[-1]

    def recent(self, n=10):
        return self._load()[-n:]

    def _load(self):
        try:
            with open(self.filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return []

    def _save(self, entries):
        with open(self.filepath, 'w', encoding='utf-8') as f:
            json.dump(entries, f, indent=2, default=str)
