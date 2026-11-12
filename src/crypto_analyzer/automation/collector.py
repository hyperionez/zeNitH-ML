import time
import schedule
from datetime import datetime, timedelta
import pandas as pd
from ..data.fetcher import BinanceFetcher
from ..config.settings import Config
from ..utils.helpers import FileManager
import logging
import os

class DataCollector:
    def __init__(self, data_folder=None):
        self.data_folder = data_folder or Config.DATA_FOLDER
        self.fetcher = BinanceFetcher()
        self.file_manager = FileManager()

        self._setup_logging()

        os.makedirs(self.data_folder, exist_ok=True)

        self.logger.info(f"DataCollector initialized")
        self.logger.info(f"Data folder: {data_folder}")

    def _setup_logging(self):
        """
        setup logging suystem
        logging akan ditulis ke:
        1. file : data collection.log (semua aktivitas)
        2. console : print ke screen (real time monitoring)
        """
        # get or create logger
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

        # clear existing handler (penting untuk jup[yter])
        # ?tanpa ini reinitialize akan pakai handler lama
        if self.logger.handlers:
            self.logger.handlers.clear()
        
        # setup format
        formatter = logging.Formatter('%(asctime)s - %(message)s')
        # file handler
        file_handler = logging.FileHandler('data_collection.log', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        # console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        # log initialization
        self.logger.info("="*50)
        self.logger.info("DataCollector Logging Started")
        self.logger.info("="*50)
    
    def fetch_with_retry(self, fetch_function, *args, max_retries=3, **kwargs):
        """
        fetch datra dengan retry mechanism
        akan retry jika gagal sampai max_retries
        """
        for attempt in range(max_retries):
            try:
                result = fetch_function(*args, **kwargs)
                if result is not None:
                    self.logger.info(f"Fetch berhasil")
                    return result
            except Exception as e:
                self.logger.error(f"Attempt {attempt + 1} gagal: {e}")
                if attempt < max_retries -1 :
                    wait_time = (attempt + 1) * 2
                    self.logger.info(f"Retry dalam {wait_time} detik....")
                    time.sleep(wait_time)
        
        self.logger.error(f"semua {max_retries} attempt gagal")
        return None
    
    def collect_current_prices(self, symbols=None):
        """
        collect current prices untuk multiple symbols
        save ke json file dengan timestamp
        """
        if symbols is None:
            symbols = Config.DEFAULT_SYMBOL
        
        self.logger.info(f'Collecting prices untuk {len(symbols)} symbols....')
        

        prices = self.fetch_with_retry(self.fetcher.fetch_multiple_prices, symbols)
        if prices:
            prices['collected_at'] =  datetime.now().isoformat()
            filename = f'{self.data_folder}/prices_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
            self.file_manager.save_json(prices, filename)
            self.logger.info(f"Saved to : {filename}")
            for symbol, data in prices.items():
                if symbol != 'collected_at':
                    self.logger.info(f"{symbol}: ${data['price']:.2f}")
            return prices
        return None
    
    def _validate_dataframe(self, df):
        """
        validate dataframe qualtiy check OHLC consistency dan missing values
        """
        if df is None or df.empty:
            self.logger.error("Dataframe kosong")
            return False
        
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        if not all(col in df.columns for col in required_cols):
            self.logger.error(f'Missing columns')
            return False
        
        #check NaN
        if df[required_cols].isnull().any().any():
            self.logger.warning("Found NaN values")
            return False

        #check OHLC Consistency
        if not (df['high'] >= df['low']).all():
            self.logger.error("Invalid OHLC: high < low")
            return False

        if not ((df['high'] >= df['close']) & (df['close'] >= df['low'])).all():
            self.logger.error("Close price outside high-low range")
            return False
        
        self.logger.info("Validation passed")
        return True
    
    def collect_historical_data(self, symbol, interval='1d', days=30):
        """
        collect historical klines data
        fetch, validate, save ke csv
        """
        self.logger.info(f"Collecting {days} days data for symbol : {symbol}")
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        df = self.fetch_with_retry(self.fetcher.fetch_historical_klines,
                                   symbol,
                                   interval,
                                   start_date.strftime("%Y-%m-%d"),
                                   end_date.strftime('%Y-%m-%d'))
        if df is not None and not df.empty:
            if self._validate_dataframe(df):
                coin = symbol.replace("USDT", "").lower()
                filename = f"{self.data_folder}/{coin}_historical_{interval}.csv"
                df = self._merge_with_existing(df, filename)
                df.to_csv(filename)

                self.logger.info(f'Saved to: {filename}')
                self.logger.info(f'Records : {len(df)}')
                self.logger.info(f"Range: {df.index[0].date()} to {df.index[-1].date()}")
                return df

        return None

    def _merge_with_existing(self, df, filename):
        """
        Gabungkan candle baru dengan CSV yang sudah ada, bukan menimpanya.

        Sebelumnya tiap koleksi harian menulis ulang file dengan hanya `days`
        terakhir (default 30), jadi histori tidak pernah menumpuk dan SMA-200
        selalu NaN - padahal Config.SMA_PERIOD memintanya. Baris duplikat
        dipilih yang terbaru karena candle hari berjalan masih bisa berubah.
        """
        if not os.path.exists(filename):
            return df.sort_index()

        try:
            existing = pd.read_csv(filename, parse_dates=['timestamp'], index_col='timestamp')
        except Exception as e:
            self.logger.warning(f'Gagal baca {filename} ({e}) - file ditulis ulang')
            return df.sort_index()

        combined = pd.concat([existing, df])
        combined = combined[~combined.index.duplicated(keep='last')].sort_index()
        self.logger.info(f'Merge: {len(existing)} baris lama + {len(df)} baru -> {len(combined)} total')
        return combined
    
    def collect_all_symbols(self, symbols=None, interval='1d', days=30):
        """
        BATCH COLLECTION untuk multiple symbols
        dengan error handling per symbol
        """
        if symbols is None:
            symbols = Config.DEFAULT_SYMBOL
        
        self.logger.info(f"Batcj collection for {len(symbols)} symbols....")
        results = {
            'succesful' : [],
            'failed' : [],
            'timestamp' : datetime.now().isoformat()
        }

        for i, symbol in enumerate(symbols, 1):
            self.logger.info(f"\n[{i}/{len(symbols)}] Processing {symbol}...")
            try:
                df = self.collect_historical_data(symbol, interval, days)
                if df is not None:
                    results['succesful'].append({
                        'symbol':symbol,
                        'records': len(df),

                    })
                else :
                    results['failed'].append({
                        'symbol': symbol,
                        'reason': 'Collection failed'
                    })
                
                if i < len(symbols):
                    time.sleep(1)
            except Exception as e:
                self.logger.error(f"Error: {e}")
                results['failed'].append({
                    'symbol': symbol,
                    'reason': str(e)
                })
        results_file = f"{self.data_folder}/batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        self.file_manager.save_json(results,results_file)

        self.logger.info(f"\n{'='*50}")
        self.logger.info(f"SUMMARY")
        self.logger.info(f"\n{'='*50}")
        self.logger.info(f"Succesful: {len(results['succesful'])}")
        self.logger.info(f"failed: {len(results['failed'])}")

        return results

    def schedule_daily_collection(self, time_str="09:00", symbols=None):
        def job():
            self.logger.info(f"\n SCHEDULED COLLECTION - {datetime.now()}")
            self.collect_all_symbols(symbols=symbols)
            self.logger.info(f'COLLECTION COMPLETE\n')
        
        schedule.every().day.at(time_str).do(job)

        self.logger.info(f"Scheduled at {time_str}")
        self.logger.info(f"Next run: {schedule.next_run()}")
        self.logger.info(f"\n Running.... Press Ctrl+C to stop")

        try:
            while True:
                schedule.run_pending()
                time.sleep(60)
        except KeyboardInterrupt:
            self.logger.info(f"\nSchduler stopped")

        
