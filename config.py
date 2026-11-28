"""
Paper Trading System — Central Config
======================================
Oka place lo anni settings. Maro file touch cheyyakkarledu.
"""

# ── Stocks (Nifty 50 — High liquidity, F&O eligible, quality universe) ───────
# Expanded from 7 → 25 stocks for faster signal accumulation.
# Strategy rules unchanged: same entry logic, 2R:1R, max 5 open positions.
TICKERS = [
    # --- Financials ---
    'HDFCBANK.NS', 'ICICIBANK.NS', 'AXISBANK.NS', 'KOTAKBANK.NS', 'SBIN.NS',

    # --- IT ---
    'TCS.NS', 'INFY.NS', 'HCLTECH.NS', 'TECHM.NS', 'WIPRO.NS',

    # --- Auto ---
    # TATAMOTORS.NS delisted on Yahoo Finance after CV/PV split (2025).
    # TMPV.NS = Tata Motors Passenger Vehicles Ltd — full history from 2015 ✅
    'MARUTI.NS', 'M&M.NS', 'TMPV.NS', 'BAJAJ-AUTO.NS',

    # --- FMCG / Consumer ---
    'HINDUNILVR.NS', 'ASIANPAINT.NS',

    # --- Healthcare ---
    'SUNPHARMA.NS', 'APOLLOHOSP.NS',

    # --- Energy / Infra ---
    'RELIANCE.NS', 'BPCL.NS', 'NTPC.NS', 'POWERGRID.NS', 'ADANIPORTS.NS',

    # --- Industrials / Others ---
    'LT.NS', 'TITAN.NS',
]

# ── Strategy Params ───────────────────────────────────────────────
ATR_SL      = 2.0     # Stop Loss  = entry - ATR_SL × ATR
ATR_TP      = 4.0     # Take Profit = entry + ATR_TP × ATR (RR 1:2)
BB_PERIOD   = 20      # Bollinger Band period
BB_STD      = 2.0     # Bollinger Band std deviation
EMA_TREND   = 200     # Trend filter EMA period
ATR_PERIOD  = 14      # ATR lookback

# ── Paper Trading Capital ─────────────────────────────────────────
CAPITAL     = 1_000_000   # ₹10 Lakh virtual capital
RISK_PCT    = 0.02        # 2% risk per trade
MAX_POS     = 5           # Max simultaneous open positions

# ── Trade Log ─────────────────────────────────────────────────────
import os
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
TRADES_FILE = os.path.join(BASE_DIR, 'paper_trades.csv')
OPEN_FILE   = os.path.join(BASE_DIR, 'open_positions.csv')
LOG_FILE    = os.path.join(BASE_DIR, 'scan_log.txt')
REC_FILE            = os.path.join(BASE_DIR, 'recommendations.csv')
STRATEGY_STATS_FILE = os.path.join(BASE_DIR, 'strategy_stats.csv')

# ── Telegram ──────────────────────────────────────────────────────
# Step 1: @BotFather lo /newbot → token copy cheyyi
# Step 2: Bot tో message pampu → @userinfobot lo chat_id telusuko
TELEGRAM_TOKEN   = os.environ.get('TELEGRAM_TOKEN', '')
TELEGRAM_CHAT_ID = os.environ.get('TELEGRAM_CHAT_ID', '')
TELEGRAM_ENABLED = True
