# configuration management - semus settings di satu tempat
import os


class Config:
    # Trading System Config
    # data-api.binance.vision adalah domain data publik Binance: endpoint dan
    # format respons identik dengan api.binance.com, read-only, tanpa auth.
    # Dipakai karena api.binance.com (dan api1-3 / api.binance.us) direset di
    # level TLS oleh sebagian ISP Indonesia - DNS resolve, lalu koneksi dipatahkan
    # saat handshake, sehingga SEMUA harga dari Binance hilang sekaligus.
    BINANCE_BASE_URL = "https://data-api.binance.vision"
    # Peta ticker -> id CoinGecko. Id WAJIB eksplisit, tidak boleh ditebak dari
    # ticker: satu ticker sering cocok dengan banyak coin (BTC juga cocok dengan
    # 'batcat', MARSCOIN dengan dua id berbeda). Tiap id di bawah sudah dicek
    # terhadap nama, market cap rank, dan harga transaksi di portofolio.json.
    COINGECKO_IDS = {
        'BTC'      : 'bitcoin',
        'SUI'      : 'sui',
        'LIT'      : 'lighter',             # BUKAN 'litentry' - lihat COINGECKO_PREFERRED
        'TRX'      : 'tron',
        'PUMP'     : 'pump',                # BUKAN 'big-pump' (harga beda 4 angka nol)
        'XAUT'     : 'tether-gold',
        'ASTER'    : 'aster-2',
        'XPL'      : 'plasma',              # BUKAN 'pulse-2'
        'MORPHO'   : 'morpho',              # BUKAN 'morpho-2' (Legacy Morpho)
        'AERO'     : 'aerodrome-finance',
        'ARX'      : 'arcium',
        'WLD'      : 'worldcoin-wld',
        'ONDO'     : 'ondo-finance',
        'XVS'      : 'venus',
        'VIRTUAL'  : 'virtual-protocol',   # harga cocok dgn VIRTUALUSDT Binance
        'ALGO'     : 'algorand',
        'PONS'     : 'pons',
        '牛来'     : 'niu-lai',
        'MARSCOIN' : 'marscoin-4',  
        'QTC'      : 'quantus',             # Quantus. BUKAN 'qubitcoin-2' (ticker QTC juga)
    }

    # Ticker yang HARUS diambil dari CoinGecko walaupun ada di Binance, karena
    # pair Binance-nya merujuk coin yang berbeda atau tidak ada sama sekali.
    COINGECKO_PREFERRED = {
        'LIT',        # LITUSDT di Binance itu Litentry, bukan Lighter yang dipegang
        'ARX',        # tidak listing di Binance
        'PONS',       # tidak listing di Binance
        '牛来',      # tidak listing di Binance
        'MARSCOIN',   # tidak listing di Binance
        'QTC',        # tidak listing di Binance
    }

    # Lapisan terakhir: token yang tidak ada di Binance MAUPUN CoinGecko
    # (biasanya token baru yang cuma punya pool DEX). Harga diambil dari
    # DexScreener memakai contract address - pool dengan likuiditas terbesar
    # yang dipakai. Isi dengan format {'TICKER': '0x... / mint address'}.
    # Cari address-nya di https://dexscreener.com lalu copy dari URL token-nya.
    #
    # PONS sudah listing di CoinGecko (id 'pons'), jadi entri di bawah ini hanya
    # cadangan kalau CoinGecko down - COINGECKO_OVERRIDES tetap dicek lebih dulu.
    DEX_OVERRIDES = {
        'PONS' : '0x39dBED3a2bd333467115dE45665cC57F813C4571',   # Robinhood Chain
    }
    REQUEST_TIMEOUT=10
    MAX_RETRIES = 3
    
    # DATA SETTINGS
    # Simbol untuk pengumpulan data historis & sinyal teknikal. Hanya pair yang
    # BENAR-BENAR ada di Binance spot DAN merujuk coin yang sama dengan yang
    # dipegang. Yang sengaja tidak ada di sini:
    #   ARXUSDT  - tidak ada di Binance, tiap koleksi selalu gagal
    #   LITUSDT  - ada di Binance, tapi itu Litentry; LIT di portofolio ini Lighter
    #   PONSUSDT - tidak ada di Binance (harga live lewat CoinGecko/DexScreener)
    #   ETHUSDT / SOLUSDT - tidak lagi dipegang
    # Ketiga coin pertama tetap dinilai benar di portofolio lewat _resolve_prices;
    # yang tidak tersedia di sini hanyalah chart historis untuk sinyal teknikal.
    DEFAULT_SYMBOL = [
        'BTCUSDT', 'SUIUSDT', 'ASTERUSDT', 'XPLUSDT', 'ONDOUSDT',
        'XVSUSDT', 'MORPHOUSDT', 'TRXUSDT', 'WLDUSDT', 'AEROUSDT',
        'PUMPUSDT', 'XAUTUSDT',
    ]
    DEFAULT_INTERVAL = '1d'
    # Satu-satunya folder data historis. Sebelumnya ada tiga nama berbeda:
    # collector menulis ke 'collected_data', report membaca 'historical_folder',
    # dan konstanta ini menunjuk 'historical_data' yang tidak pernah dibuat -
    # akibatnya laporan dihitung dari CSV basi, bukan dari data yang baru diambil.
    DATA_FOLDER = 'collected_data'
    
    # ANALYSIS SETTINGS
    SMA_PERIOD = [20,50,200]
    RSI_PERIOD = 14
    MACD_FAST = 12
    MACD_SLOW = 26
    MACD_SIGNAL = 9

    # RISK SETTINGS
    MAX_POSITION_SIZE = 0.25
    STOP_LOSS_PCT = 0.1
    TAKE_PROFIT_PCT = 0.25

    # DISCIPLINE SETTINGS - enforced by crypto_analyzer.risk.rules_engine
    MAX_DAILY_LOSS_PCT = 0.05      # circuit breaker: block new buys if equity drops this much vs today's open
    MAX_OPEN_POSITIONS = 8         # soft cap on number of distinct coins held at once
    MIN_CASH_RESERVE_PCT = 0.10    # keep at least this much of the portfolio in USDT

    # ALERTING (optional) - set these to push check_alerts() output to your phone.
    # Leave as None to keep alerts log-file-only (crypto_analyzer.risk.notifier.AlertNotifier no-ops).
    # Dibaca dari environment variable, bukan ditulis di source - file ini
    # ikut ter-commit dan ter-backup, token tidak boleh ikut di dalamnya.
    #   PowerShell : $env:TELEGRAM_BOT_TOKEN = "..."
    #   bash       : export TELEGRAM_BOT_TOKEN="..."
    TELEGRAM_BOT_TOKEN = os.environ.get('TELEGRAM_BOT_TOKEN')
    TELEGRAM_CHAT_ID = os.environ.get('TELEGRAM_CHAT_ID')
    DISCORD_WEBHOOK_URL = os.environ.get('DISCORD_WEBHOOK_URL')

    # PORTOFOLIO SETTINGS
    INITIAL_CAPITAL = 10000

    @classmethod
    def get_api_endpoint(cls, endpoint):
        # get full api
        return f"{cls.BINANCE_BASE_URL}{endpoint}"