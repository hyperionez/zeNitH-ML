"""
Pushes alerts to Telegram and/or a Discord webhook - a circuit breaker you
don't see until you open a log file isn't a circuit breaker. Safe no-op if
nothing is configured in Config.
"""
import requests

from ..config.settings import Config


class AlertNotifier:
    def __init__(self, telegram_token=None, telegram_chat_id=None, discord_webhook_url=None):
        self.telegram_token = telegram_token or getattr(Config, 'TELEGRAM_BOT_TOKEN', None)
        self.telegram_chat_id = telegram_chat_id or getattr(Config, 'TELEGRAM_CHAT_ID', None)
        self.discord_webhook_url = discord_webhook_url or getattr(Config, 'DISCORD_WEBHOOK_URL', None)

    def is_configured(self):
        return bool((self.telegram_token and self.telegram_chat_id) or self.discord_webhook_url)

    def send_alerts(self, alerts, title="Portfolio Alert"):
        if not alerts:
            return False
        message = f"{title}\n" + "\n".join(f"- {a}" for a in alerts)
        return self.send(message)

    def send(self, message):
        if not self.is_configured():
            return False
        sent = False
        if self.telegram_token and self.telegram_chat_id:
            sent = self._send_telegram(message) or sent
        if self.discord_webhook_url:
            sent = self._send_discord(message) or sent
        return sent

    def _send_telegram(self, message):
        url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
        try:
            resp = requests.post(url, json={'chat_id': self.telegram_chat_id, 'text': message}, timeout=10)
            return resp.ok
        except Exception as e:
            print(f"Telegram alert failed: {e}")
            return False

    def _send_discord(self, message):
        try:
            resp = requests.post(self.discord_webhook_url, json={'content': message}, timeout=10)
            return resp.ok
        except Exception as e:
            print(f"Discord alert failed: {e}")
            return False
