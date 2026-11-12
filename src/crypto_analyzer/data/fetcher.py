# data fetching module - reuse code dari modul 3.2 3.3
import requests 
import pandas as pd
from datetime import datetime
import time
from ..config.settings import Config

class BinanceFetcher:
    def __init__(self):
        self.base_url = Config.BINANCE_BASE_URL
        self.timeout = Config.REQUEST_TIMEOUT

    def _get(self, path, params=None, label=''):
        """
        GET dengan retry + backoff.

        Tanpa retry, satu gangguan jaringan sekejap membuat fetch_multiple_prices
        mengembalikan None, dan SELURUH harga dari Binance hilang sekaligus -
        valuasi portofolio ikut kehilangan belasan posisi hanya karena satu paket
        gagal. Untuk pemblokiran permanen retry tidak menolong; itu ditangani
        lapisan cadangan CoinGecko di PortofolioTracker._resolve_prices.
        """
        url = f"{self.base_url}{path}"
        last_error = None
        for attempt in range(Config.MAX_RETRIES):
            try:
                response = requests.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                return response.json()
            except Exception as e:
                last_error = e
                if attempt < Config.MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)

        print(f'Error fetching {label or path} setelah {Config.MAX_RETRIES} percobaan: {last_error}')
        return None

    def fetch_current_price(self, symbol):
        # fetch curr price for single symbol code dari modul 3.2
        data = self._get('/api/v3/ticker/price', params={'symbol': symbol}, label=symbol)
        if data is None:
            return None
        return {
            'symbol' : symbol,
            'price' : float(data['price']),
            'timestamp' : datetime.now()
        }

    def fetch_multiple_prices(self, symbols):
        # fetch prices untuk multiple symbols
        all_prices = self._get('/api/v3/ticker/price', label='semua harga')
        if all_prices is None:
            return None

        result = {}
        for item in all_prices:
            if item['symbol'] in symbols:
                result[item['symbol']] = {
                    'price' : float(item['price']),
                    'timestamp' : datetime.now()
                }
        return result
    
    def fetch_historical_klines(self, symbol, interval, start_date, end_date=None) :
        # fetch historical klines data code modul 3.3
        start_ts = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
        if end_date:
            end_ts = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp() * 1000)
        else : 
            end_ts = int(datetime.now().timestamp() * 1000)
        all_klines = []
        curr_start = start_ts
        print(f'Fetching {symbol} from {start_date} to {end_date or "today"}...')

        while(curr_start < end_ts):
            url = f'{self.base_url}/api/v3/klines'
            params = {
                'symbol' : symbol,
                'interval' : interval,
                'startTime' : curr_start,
                "endTime" : end_ts
            }
            
            try:
                response = requests.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                klines = response.json()
                if not klines:
                    break
                all_klines.extend(klines)
                curr_start = klines[-1][6] + 1
                time.sleep(0.1)
            except Exception as e:
                print(f'Error {e}')
                break
                
        print(f'Total Fetched : {len(all_klines)} candles')
        return self._klines_to_dataframe(all_klines)
    
    def _klines_to_dataframe(self, klines_data):
        if not klines_data:
            return None

        columns = [
            'timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time',
            'quote_volume', 'trades', 'taker_buy_base', 'taker_buy_quote', 'ignore',
        ]

        df = pd.DataFrame(klines_data, columns=columns)
        price_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in price_cols:
            df[col] = df[col].astype(float)
        
        df.set_index('timestamp', inplace=True)
        df.index = pd.to_datetime(df.index, unit='ms')
        return df[['open', 'high', 'low', 'close', 'volume']]
    
    def fetch_and_save(self, symbol, interval, start_date, end_date=None, filename=None):
        """
        fetch historical data and save to csv
        Args : 
            symbol : Trading pair
            interval : timeframe
            start-date : start date
            end)_date : end (optional)
            filename : output filename (optional)

        Returns:
            tuple : {dataframe, filename}
        """
        df = self.fetch_historical_klines(symbol, interval, start_date, end_date)
        if df is None:
            print('failed to fetch data')
            return None, None
        
        if filename is None:
            symbol_clean = symbol.replace('USDT', '').lower()
            filename = f"{symbol_clean}_historical.csv"

        df.to_csv(filename)
        print(f'\n data save to : {filename}')
        print(f'Rows : {len(df)}')
        print(f'Columns : {list(df.columns)}')

        return df, filename
