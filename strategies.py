"""
Algo Trading — Strategy Definitions
EMA Crossover, RSI Breakout, MACD strategies
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────────
# HELPER: Technical Indicators (no ta-lib needed)
# ─────────────────────────────────────────────────

def calc_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def calc_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calc_macd(series, fast=12, slow=26, signal=9):
    ema_fast   = calc_ema(series, fast)
    ema_slow   = calc_ema(series, slow)
    macd_line  = ema_fast - ema_slow
    signal_line= calc_ema(macd_line, signal)
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram

def calc_bollinger(series, period=20, std_dev=2):
    sma   = series.rolling(period).mean()
    std   = series.rolling(period).std()
    upper = sma + std_dev * std
    lower = sma - std_dev * std
    return upper, sma, lower

def calc_atr(df, period=14):
    h, l, c = df['High'], df['Low'], df['Close']
    tr = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ─────────────────────────────────────────────────
# STRATEGY 1: EMA Crossover
# BUY  when fast EMA crosses above slow EMA
# SELL when fast EMA crosses below slow EMA
# ─────────────────────────────────────────────────

def strategy_ema_crossover(df, fast=9, slow=21):
    """
    Classic EMA crossover strategy
    fast=9, slow=21 (short term)
    or fast=20, slow=50 (medium term)
    """
    df = df.copy()
    df['ema_fast'] = calc_ema(df['Close'], fast)
    df['ema_slow'] = calc_ema(df['Close'], slow)

    df['signal'] = 0
    df.loc[df['ema_fast'] > df['ema_slow'], 'signal'] = 1   # bullish
    df.loc[df['ema_fast'] < df['ema_slow'], 'signal'] = -1  # bearish

    # Generate trade signals on crossover only
    df['position'] = df['signal'].diff()
    df['buy']  = df['position'] == 2    # -1 → 1 crossover
    df['sell'] = df['position'] == -2   # 1 → -1 crossover

    return df

# ─────────────────────────────────────────────────
# STRATEGY 2: RSI Breakout
# BUY  when RSI crosses above oversold (30)
# SELL when RSI crosses above overbought (70)
# ─────────────────────────────────────────────────

def strategy_rsi(df, period=14, oversold=30, overbought=70):
    """
    RSI mean-reversion strategy
    Buy when RSI comes back from oversold zone
    Sell when RSI enters overbought zone
    """
    df = df.copy()
    df['rsi'] = calc_rsi(df['Close'], period)

    df['buy']  = (df['rsi'].shift(1) < oversold)  & (df['rsi'] >= oversold)
    df['sell'] = (df['rsi'].shift(1) < overbought) & (df['rsi'] >= overbought)

    return df

# ─────────────────────────────────────────────────
# STRATEGY 3: MACD Signal Line Crossover
# BUY  when MACD line crosses above signal line
# SELL when MACD line crosses below signal line
# ─────────────────────────────────────────────────

def strategy_macd(df, fast=12, slow=26, signal=9):
    """
    MACD crossover strategy
    """
    df = df.copy()
    df['macd'], df['macd_signal'], df['macd_hist'] = calc_macd(
        df['Close'], fast, slow, signal
    )

    crossover = (df['macd'] - df['macd_signal']).diff()
    df['buy']  = (crossover > 0) & (df['macd'] < 0)   # bullish crossover below 0
    df['sell'] = (crossover < 0) & (df['macd'] > 0)   # bearish crossover above 0

    return df

# ─────────────────────────────────────────────────
# STRATEGY 4: RSI + EMA Combined (Trend Filter)
# Only buy RSI signals when price is above EMA200
# ─────────────────────────────────────────────────

def strategy_rsi_ema_combo(df, rsi_period=14, ema_trend=200,
                            oversold=35, overbought=65):
    """
    Combined RSI + Trend Filter
    More accurate — avoids trading against trend
    """
    df = df.copy()
    df['rsi']       = calc_rsi(df['Close'], rsi_period)
    df['ema_trend'] = calc_ema(df['Close'], ema_trend)
    df['above_ema'] = df['Close'] > df['ema_trend']

    # Buy only when in uptrend AND RSI exits oversold
    df['buy']  = (
        df['above_ema'] &
        (df['rsi'].shift(1) < oversold) &
        (df['rsi'] >= oversold)
    )
    # Sell when RSI enters overbought
    df['sell'] = df['rsi'] >= overbought

    return df

# ─────────────────────────────────────────────────
# STRATEGY 5: Bollinger Band Squeeze
# BUY  when price bounces from lower band
# SELL when price touches upper band
# ─────────────────────────────────────────────────

def strategy_bollinger(df, period=20, std_dev=2):
    """
    Bollinger Bands mean-reversion strategy
    """
    df = df.copy()
    df['bb_upper'], df['bb_mid'], df['bb_lower'] = calc_bollinger(
        df['Close'], period, std_dev
    )
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid']

    df['buy']  = (
        (df['Close'].shift(1) <= df['bb_lower'].shift(1)) &
        (df['Close'] > df['bb_lower'])
    )
    df['sell'] = df['Close'] >= df['bb_upper']

    return df


# ─────────────────────────────────────────────────
# STRATEGY REGISTRY
# ─────────────────────────────────────────────────

STRATEGIES = {
    'ema_crossover' : (strategy_ema_crossover,  'EMA 9/21 Crossover'),
    'rsi'           : (strategy_rsi,             'RSI Breakout'),
    'macd'          : (strategy_macd,            'MACD Signal Cross'),
    'rsi_ema_combo' : (strategy_rsi_ema_combo,   'RSI + EMA Trend Filter'),
    'bollinger'     : (strategy_bollinger,       'Bollinger Band Bounce'),
}

def apply_strategy(name, df, **kwargs):
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {name}. Choose from: {list(STRATEGIES)}")
    fn, label = STRATEGIES[name]
    return fn(df, **kwargs), label


if __name__ == '__main__':
    import yfinance as yf
    df = yf.download('TCS.NS', period='1y', progress=False)
    df, label = apply_strategy('ema_crossover', df)
    buys  = df['buy'].sum()
    sells = df['sell'].sum()
    print(f'Strategy: {label}')
    print(f'Buy signals:  {buys}')
    print(f'Sell signals: {sells}')
