import pandas as pd
import numpy as np
import pandas_ta as ta


def compute_features(df, benchmark_df=None, asset_type='equity'):
    df = df.copy()

    df['sma_20']  = ta.sma(df['Close'], length=20)  / df['Close']
    df['sma_50']  = ta.sma(df['Close'], length=50)  / df['Close']
    df['sma_200'] = ta.sma(df['Close'], length=200) / df['Close']

    df['rsi_14'] = ta.rsi(df['Close'], length=14)
    macd = ta.macd(df['Close'])
    if macd is not None:
        df['macd']        = macd['MACD_12_26_9']  / df['Close']
        df['macd_signal'] = macd['MACDs_12_26_9'] / df['Close']
        df['macd_hist']   = macd['MACDh_12_26_9'] / df['Close']

    df['roc_10'] = df['Close'].pct_change(10)
    df['roc_20'] = df['Close'].pct_change(20)

    if asset_type != 'crypto':
        stoch = ta.stoch(df['High'], df['Low'], df['Close'])
        if stoch is not None:
            df['stoch_k'] = stoch['STOCHk_14_3_3'] / 100.0

        mfi = ta.mfi(df['High'], df['Low'], df['Close'], df['Volume'], length=14)
        if mfi is not None:
            df['mfi_14'] = mfi / 100.0

        adx_df = ta.adx(df['High'], df['Low'], df['Close'], length=14)
        if adx_df is not None:
            df['adx_14'] = adx_df['ADX_14'] / 100.0

        sma_10 = df['Close'].rolling(10).mean()
        df['price_vs_10sma'] = (df['Close'] / sma_10) - 1.0

    df['atr_14'] = ta.atr(df['High'], df['Low'], df['Close'], length=14) / df['Close']
    bbands = ta.bbands(df['Close'], length=20, std=2)
    if bbands is not None:
        df['bb_width'] = (bbands['BBU_20_2.0_2.0'] - bbands['BBL_20_2.0_2.0']) / bbands['BBM_20_2.0_2.0']
        df['bb_pct']   = (df['Close'] - bbands['BBL_20_2.0_2.0']) / (bbands['BBU_20_2.0_2.0'] - bbands['BBL_20_2.0_2.0'])

    df['obv'] = ta.obv(df['Close'], df['Volume'])
    if 'obv' in df.columns:
        df['obv_ma']     = df['obv'] / df['obv'].rolling(20).mean()
        df['obv_zscore'] = (df['obv'] - df['obv'].rolling(60).mean()) / df['obv'].rolling(60).std()
        df.drop(columns=['obv'], inplace=True)

    o, h, l, c = df['Open'], df['High'], df['Low'], df['Close']
    body     = (c - o).abs()
    hl_range = h - l

    df['pattern_doji'] = (body < 0.1 * hl_range).astype(int)

    prev_body = body.shift(1)
    prev_o, prev_c = o.shift(1), c.shift(1)
    bullish_engulfing = (c > o) & (prev_o > prev_c) & (c >= prev_o) & (o <= prev_c) & (body > prev_body)
    bearish_engulfing = (o > c) & (prev_c > prev_o) & (o >= prev_c) & (c <= prev_o) & (body > prev_body)
    df['pattern_engulfing'] = 0
    df.loc[bullish_engulfing, 'pattern_engulfing'] = 1
    df.loc[bearish_engulfing, 'pattern_engulfing'] = -1

    lower_shadow = pd.concat([o, c], axis=1).min(axis=1) - l
    upper_shadow = h - pd.concat([o, c], axis=1).max(axis=1)
    df['pattern_hammer'] = ((lower_shadow > 2 * body) & (upper_shadow < 0.1 * hl_range)).astype(int)

    log_returns = np.log(df['Close'] / df['Close'].shift(1))

    df['vol_20d']   = log_returns.rolling(20).std() * np.sqrt(252)
    df['vol_ratio'] = log_returns.rolling(5).std() / log_returns.rolling(60).std()

    df['above_200sma'] = (df['Close'] > df['Close'].rolling(200).mean()).astype(int)
    df['above_50sma']  = (df['Close'] > df['Close'].rolling(50).mean()).astype(int)

    rolling_peak = df['Close'].rolling(252).max()
    df['drawdown_from_peak'] = (df['Close'] - rolling_peak) / rolling_peak

    if benchmark_df is not None:
        aligned_bm = benchmark_df['Close'].reindex(df.index, method='ffill')
        df['rs_vs_benchmark_20d'] = df['Close'].pct_change(20) - aligned_bm.pct_change(20)
    else:
        df['rs_vs_benchmark_20d'] = 0.0

    df.dropna(inplace=True)
    return df


def triple_barrier_label(df, max_bars=20, tp_mult=2.0, sl_mult=1.5):
    labels = []
    atr    = ta.atr(df['High'], df['Low'], df['Close'], length=14)
    closes = df['Close'].values
    atrs   = atr.values
    n      = len(df)

    for i in range(n - max_bars):
        entry = closes[i]
        vol   = atrs[i]

        if np.isnan(vol) or vol <= 0:
            labels.append(0)
            continue

        upper = entry + vol * tp_mult
        lower = entry - vol * sl_mult

        label = 0
        for j in range(1, max_bars + 1):
            future = closes[i + j]
            if future >= upper:
                label = 1
                break
            elif future <= lower:
                label = -1
                break
        labels.append(label)

    labels.extend([0] * max_bars)
    df['label'] = labels
    df = df.iloc[:-max_bars]
    return df


if __name__ == '__main__':
    df    = pd.read_parquet('data/RELIANCE.NS.parquet')
    nifty = pd.read_parquet('data/^NSEI.parquet')
    print("Original shape:", df.shape)
    df_features = compute_features(df, nifty, asset_type='equity')
    print("Shape after features:", df_features.shape)
    print("Columns:", list(df_features.columns))
    df_labeled = triple_barrier_label(df_features)
    print("Shape after labels:", df_labeled.shape)
    print("Label distribution:\n", df_labeled['label'].value_counts())
