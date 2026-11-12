import schedule
import time
from datetime import datetime
import logging

from crypto_analyzer.config.settings import Config
from crypto_analyzer.automation.collector import DataCollector
from crypto_analyzer.portofolio.tracker import PortofolioTracker
from crypto_analyzer.reporting.generator import ReportGenerator
from crypto_analyzer.reporting.html_generator import HTMLGenerator
from crypto_analyzer.risk.rules_engine import RiskRules, EquityTracker
from crypto_analyzer.risk.journal import TradeJournal
from crypto_analyzer.risk.notifier import AlertNotifier

class CryptoTradingSystem:
    """
    MAIN SYSTEM CONTROLER
    """
    def __init__(self):
        self._setup_logging()

        self.logger.info("Initializing Crypto Trading System.....")
        self.collector = DataCollector()
        self.portofolio = PortofolioTracker()
        # Satu tracker dibagi ke semua komponen - lihat catatan di
        # ReportGenerator.__init__ soal salinan state yang basi.
        self.report_gen = ReportGenerator(self.portofolio)
        self.html_gen = HTMLGenerator(self.portofolio)
        self.equity = EquityTracker()
        self.risk = RiskRules(self.portofolio, self.equity)
        self.journal = TradeJournal()
        self.notifier = AlertNotifier()

        self.logger.info("System initialized successfully")

    def disciplined_trade(self, coin, transaction_type, amount, price, thesis, invalidation,
                          override=False, settle_in_usdt=True):
        """
        The only front door for placing a trade with discipline enforced:
        - checks position size / cash reserve / open-position count / daily circuit breaker
        - refuses BLOCK-level violations unless override=True
        - requires a written thesis and invalidation point, logged permanently to the journal

        settle_in_usdt diteruskan ke add_transaction: False kalau dana trade ini
        datang dari luar saldo USDT (mis. beli langsung pakai rupiah) atau kalau
        ini tukar coin-ke-coin. Lihat PortofolioTracker.add_transaction.
        """
        valuation = self.portofolio.get_current_valuation()
        violations = self.risk.evaluate_trade(coin, transaction_type, amount, price, valuation)
        blocks = [v for v in violations if v.level == 'BLOCK']

        for v in violations:
            self.logger.warning(f"RISK CHECK - {v}")

        if blocks and not override:
            self.logger.error(f"TRADE BLOCKED: {coin} {transaction_type} {amount}@{price} - {'; '.join(str(b) for b in blocks)}")
            return False

        self.portofolio.add_transaction(coin, transaction_type, amount, price,
                                        settle_in_usdt=settle_in_usdt)
        self.journal.log_entry(coin, transaction_type, amount, price, thesis, invalidation, violations=violations)
        self.logger.info(f"Trade journaled: {transaction_type} {amount} {coin} @ {price} - {thesis}")
        return True

    def _setup_logging(self):
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('trading_system.log', encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger('TradingSystem')

    def morning_routine(self):
        self.logger.info("\n" + "="*80)
        self.logger.info("MORNING ROUTINE STARTED")
        self.logger.info("="*80)
        try:
            self.logger.info("\n Step 1: Collecting market data...")
            self.collector.collect_all_symbols(Config.DEFAULT_SYMBOL)

            self.logger.info("\n Step 2: Updating portofolio....")
            valuation = self.portofolio.get_current_valuation()
            if valuation:
                self.portofolio.display_summary(valuation)
                self.equity.record(valuation['total_value'])
                self.check_alerts(valuation)

            self.logger.info("\n Step 3: Generating reports....")

            txt_report = self.report_gen.generate_and_save()
            self.logger.info(f"text report: {txt_report}")

            html_report = self.html_gen.save_html_reports()
            self.logger.info(f"HTML Reports : {html_report}")
        except Exception as e:
            self.logger.error(f"Error in mourning routine : {e}")
    
    def check_alerts(self, valuation):
        if not valuation:
            return []

        alerts = self.risk.check_portfolio_health(valuation)

        daily_pnl = self.equity.daily_pnl_pct(valuation['total_value'])
        if daily_pnl is not None and daily_pnl <= -Config.MAX_DAILY_LOSS_PCT * 100:
            alerts.append(f"CIRCUIT BREAKER: portfolio down {daily_pnl:.2f}% today (limit -{Config.MAX_DAILY_LOSS_PCT * 100:.0f}%)")

        if alerts:
            self.logger.warning("\n ALERTS DETECTED:")
            for alert in alerts:
                self.logger.warning(f" {alert}")
            if self.notifier.is_configured():
                self.notifier.send_alerts(alerts)
        else :
            self.logger.info("No alerts - all system normal")
        return alerts
        
    def hourly_check(self):
        try:
            self.logger.info("\n Hourly check...")
            #quick price update
            prices = self.collector.collect_current_prices()
            # udpate portofolio valuation
            valuation = self.portofolio.get_current_valuation()
            if valuation:
                self.check_alerts(valuation)
            self.logger.info('Hourly check complete')
        except Exception as e:
            self.logger.error(f'Error in hourly check : {e}')
    
    def evening_check(self):
        self.logger.info("\n" + "="*80)
        self.logger.info("EVENING SUMMARY")
        self.logger.info("="*80)

        try:
            valuation = self.portofolio.get_current_valuation()
            if valuation:
                daily_pnl = self.equity.daily_pnl_pct(valuation['total_value'])
                self.equity.record(valuation['total_value'])
                self.logger.info(f'\n End of Dayt Summary:')
                self.logger.info(f"Total Value: ${valuation['total_value']:.2f}")
                self.logger.info(f"Total PnL (all-time): ${valuation['total_pnl']:.2f} ({valuation['total_pnl_pct']:+.2f}%)")
                if daily_pnl is not None:
                    self.logger.info(f"Today's move: {daily_pnl:+.2f}%")
                self.logger.info("\n Evening summary complete")
        except Exception as e:
            self.logger.error(f"Error in evening summary P: {e}")
    
    def run_scheduled_system(self):
        self.logger.info("\n" + "="*80)
        self.logger.info("STARTING AUTOMATED TRADING SYSTEM")
        self.logger.info("=" *80)
        schedule.every().day.at("08:00").do(self.morning_routine)
        self.logger.info("Scheduled: Morning routien at 08:00")

        for hour in range (9,21):
            schedule.every().day.at(f"{hour:02d}:00").do(self.hourly_check)
        self.logger.info("Scheduled: Hourly check from 09:00 to 21:00")

        schedule.every().day.at("20:00").do(self.evening_check)
        self.logger.info("Scheduled: Eveneing Summary at 20:00")

        self.logger.info(f"\n Next scheduled run: {schedule.next_run()}")

        self.logger.info("\n System is now running. Press Ctrl+C to stop\n")

        try:
            while True:
                schedule.run_pending()
                time.sleep(60)
        except KeyboardInterrupt:
            self.logger.info("\n System stopped by user")

        
    def run_manual_analysis(self):
        self.logger.info('\n' + '='*80)
        self.logger.info("MANUAL ANALYSIS MODE")
        self.logger.info("="*80)

        self.logger.info('\n 1. Collecting data')
        self.collector.collect_all_symbols(days=60)

        self.logger.info("\n 2. Analyzing Portofolio...")
        valuation = self.portofolio.get_current_valuation()
        self.portofolio.display_summary(valuation)

        self.logger.info("\n 3. Generating signals.....")
        for symbol in Config.DEFAULT_SYMBOL[:3]:
            print(self.report_gen.generate_technical_signals(symbol))
        
        self.logger.info('\n 4. Creatin reports')
        self.report_gen.generate_and_save()
        self.html_gen.save_html_reports()

        self.logger.info("\n Manual analysis complete!")


if __name__ == '__main__':
    import sys

    system = CryptoTradingSystem()
    mode = sys.argv[1] if len(sys.argv) > 1 else 'manual'

    if mode == 'schedule':
        system.run_scheduled_system()
    else:
        system.run_manual_analysis()

