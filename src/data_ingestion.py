import yfinance as yf
import pandas as pd
import os
import time

os.makedirs('data', exist_ok=True)

high_alpha_universe = {
    'indian_largecap': ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS', '^NSEI'],
    'indian_smallcap': ['ZOMATO.NS', 'IRCTC.NS', 'TATAMOTORS.NS', 'SUZLON.NS', 'IRFC.NS', 'RAILVIKAS.NS', 'TATAPOWER.NS', 'ADANIGREEN.NS', 'YESBANK.NS', 'IDEA.NS'],
    'crypto': ['BTC-USD', 'ETH-USD', 'SOL-USD', 'BNB-USD'],
    'commodity_etf': ['GOLDBEES.NS', 'SILVERBEES.NS'],
    'us_tech': ['NVDA', 'TSLA', 'PLTR', 'MSTR', 'SPY'],
}

start_dates = {
    'indian_largecap': '2010-01-01',
    'indian_smallcap': '2015-01-01',
    'crypto':          '2018-01-01',
    'commodity_etf':   '2010-01-01',
    'us_tech':         '2015-01-01',
}

end_date = '2026-05-01'

print("Downloading expanded multi-asset universe...")

for asset_class, tickers in high_alpha_universe.items():
    for ticker in tickers:
        print(f"Fetching {ticker}...")
        success = False
        for attempt in range(3):
            try:
                df = yf.download(ticker, start=start_dates[asset_class], end=end_date, progress=False)
                if not df.empty:
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.droplevel(1)
                    file_path = f'data/{ticker}.parquet'
                    df.to_parquet(file_path)
                    print(f"Saved {ticker} to {file_path} (Shape: {df.shape})")
                    success = True
                    break
                else:
                    print(f"Attempt {attempt + 1}: No data found for {ticker}")
                    time.sleep(2)
            except Exception as e:
                print(f"Attempt {attempt + 1} Failed to download {ticker}: {e}")
                time.sleep(2)
        if not success:
            print(f"FAILED to download {ticker} completely.")

print("Data ingestion complete.")
