"""
Paper Trade Scanner — v2
=========================
Improvements:
  ✅ Rejection reasons — exactly why each stock was skipped
  ✅ Setup Score (0–10) — how close each stock is to a signal
  ✅ Watchlist auto-generated → watchlist.csv
  ✅ --date YYYY-MM-DD  → historical mode (signal validation)
  ✅ Cron-ready, clean terminal output

Usage:
  python paper_trade.py                     → today's live scan
  python paper_trade.py --status            → dashboard only
  python paper_trade.py --date 2026-04-15   → historical backtest-match test
  python paper_trade.py --dry-run           → scan without saving
"""

import argparse
import os
import sys
from datetime import datetime, date, timedelta

import yfinance as yf
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    TICKERS, ATR_SL, ATR_TP, BB_PERIOD, BB_STD,
    EMA_TREND, ATR_PERIOD, CAPITAL, RISK_PCT, MAX_POS,
    LOG_FILE, BASE_DIR, REC_FILE
)
from telegram_bot  import (alert_buy_signal, alert_exit,
                            alert_daily_summary, alert_no_signals)
from trade_tracker import (open_trade, close_trade,
                            load_open, load_closed, print_dashboard)
from outcome_engine  import (track_outcomes, explain_signal_short,
                              update_strategy_db, update_strategy_stats,
                              print_strategy_stats, query_strategy)

WATCHLIST_FILE = os.path.join(BASE_DIR, 'watchlist.csv')

REC_COLS = [
    'signal_id',      # auto-increment — future AI analysis ki unique key
    'signal_date', 'stock', 'score',
    'entry', 'sl', 'target', 'rr',
    'status',         # OPEN → TARGET_HIT / STOP_LOSS / SELL_SIGNAL
    'exit_price', 'pnl', 'pct', 'hold_days',
    'market_regime',  # BULL / BEAR / SIDEWAYS
    'explanation',    # AI explanation — why selected
    'price_5d', 'return_5d',    # 5-day raw price return
    'price_10d', 'return_10d',  # 10-day raw price return
    'price_20d', 'return_20d',  # 20-day raw price return
]


def _detect_market_regime() -> str:
    """
    Nifty50 (^NSEI) price vs EMA200 తో market regime detect చేస్తుంది.
      price > EMA200 × 1.02  → BULL
      price < EMA200 × 0.98  → BEAR
      otherwise              → SIDEWAYS
    """
    try:
        import yfinance as yf
        nifty = yf.download('^NSEI', period='1y', progress=False, auto_adjust=True)
        if isinstance(nifty.columns, pd.MultiIndex):
            nifty.columns = nifty.columns.get_level_values(0)
        close  = nifty['Close'].dropna()
        ema200 = close.ewm(span=200, adjust=False).mean().iloc[-1]
        price  = float(close.iloc[-1])
        if   price > ema200 * 1.02:  return 'BULL'
        elif price < ema200 * 0.98:  return 'BEAR'
        else:                        return 'SIDEWAYS'
    except Exception:
        return 'UNKNOWN'


def save_recommendation(stock: str, score: int, entry: float,
                        sl: float, target: float, rr: float,
                        passed: list = None, failed: list = None):
    """Signal fire అయిన ప్రతిసారీ recommendations.csv లో append చేస్తుంది."""
    if os.path.exists(REC_FILE):
        df      = pd.read_csv(REC_FILE)
        next_id = int(df['signal_id'].max()) + 1 if not df.empty else 1
    else:
        df      = pd.DataFrame(columns=REC_COLS)
        next_id = 1

    regime = _detect_market_regime()

    # AI Explanation
    explanation = explain_signal_short(
        stock=stock, score=score,
        passed=passed or [], regime=regime, rr=rr
    ) if passed else f"Score {score}/10 | {regime}"

    row = {
        'signal_id':     next_id,
        'signal_date':   datetime.now().strftime('%Y-%m-%d'),
        'stock':         stock,
        'score':         score,
        'entry':         round(entry, 2),
        'sl':            round(sl, 2),
        'target':        round(target, 2),
        'rr':            rr,
        'status':        'OPEN',
        'exit_price':    '', 'pnl': '', 'pct': '', 'hold_days': '',
        'market_regime': regime,
        'explanation':   explanation,
        'price_5d': '', 'return_5d': '',
        'price_10d': '', 'return_10d': '',
        'price_20d': '', 'return_20d': '',
    }
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(REC_FILE, index=False)
    print(f"  📝 Rec #{next_id} saved → {stock} @ ₹{entry:.2f}  [{regime}]")


def print_rec_analytics():
    """Recommendations.csv నుండి — best stocks, WR, PF, hold days."""
    if not os.path.exists(REC_FILE):
        print("  ⚠️  recommendations.csv not found. Run daily scan first.")
        return

    df = pd.read_csv(REC_FILE)
    if df.empty:
        print("  ⚠️  No recommendations yet.")
        return

    total  = len(df)
    closed = df[df['status'] != 'OPEN'].copy()
    open_c = df[df['status'] == 'OPEN']

    print(f"\n{'═'*58}")
    print(f"  📋  RECOMMENDATION ANALYTICS  (Master DB)")
    print(f"{'═'*58}")
    print(f"  Signal IDs       : #{int(df['signal_id'].min())} → #{int(df['signal_id'].max())}")
    print(f"  Total signals    : {total}")
    print(f"  Open             : {len(open_c)}")
    print(f"  Closed           : {len(closed)}")

    if closed.empty:
        print(f"\n  ⏳  No closed signals yet. Continue daily scanning.")
        if not open_c.empty:
            print(f"\n  🔓  OPEN SIGNALS")
            print(f"  {'─'*52}")
            for _, r in open_c.iterrows():
                print(f"  #{int(r['signal_id']):<3}  {r['stock']:<13} "
                      f"{r['signal_date']}  Entry ₹{float(r['entry']):,.2f}"
                      f"  SL ₹{float(r['sl']):,.2f}  TP ₹{float(r['target']):,.2f}")
        print(f"\n{'═'*58}\n")
        return

    closed['pnl']       = pd.to_numeric(closed['pnl'],       errors='coerce').fillna(0)
    closed['pct']       = pd.to_numeric(closed['pct'],       errors='coerce').fillna(0)
    closed['hold_days'] = pd.to_numeric(closed['hold_days'], errors='coerce').fillna(0)
    closed['win']       = closed['pnl'] > 0

    t  = len(closed); w = closed['win'].sum()
    gp = closed[closed['pnl'] > 0]['pnl'].sum()
    gl = abs(closed[closed['pnl'] < 0]['pnl'].sum())
    pf = round(gp / gl if gl > 0 else 999, 2)
    wr = round(w / t * 100, 1)
    avg_hold = round(closed['hold_days'].mean(), 1)

    # Expectancy = (WR × AvgWin₹) − (LR × AvgLoss₹)
    l  = t - w
    avg_win_r  = closed[closed['pnl'] > 0]['pnl'].mean()  if w > 0 else 0
    avg_loss_r = abs(closed[closed['pnl'] < 0]['pnl'].mean()) if l > 0 else 0
    expectancy = round(w/t * avg_win_r - l/t * avg_loss_r)

    wr_f  = '✅' if wr  >= 55 else '⚠️'
    pf_f  = '✅' if pf  >= 2  else '⚠️'
    ex_f  = '✅' if expectancy > 0 else '❌'

    print(f"\n  📊  OVERALL PERFORMANCE")
    print(f"  {'─'*52}")
    print(f"  Win Rate         : {wr}%  {wr_f}")
    print(f"  Profit Factor    : {pf}  {pf_f}")
    print(f"  Net PnL          : ₹{gp-gl:>+,.0f}")
    print(f"  Avg Win          : +{closed[closed['pnl']>0]['pct'].mean():.1f}%")
    print(f"  Avg Loss         :  {closed[closed['pnl']<0]['pct'].mean():.1f}%")
    print(f"  Avg Hold Days    : {avg_hold} days")
    print(f"  Expectancy       : ₹{expectancy:>+,}/trade  {ex_f}")

    # ── By status ──
    print(f"\n  🔖  BY STATUS")
    print(f"  {'─'*52}")
    for status, grp in closed.groupby('status'):
        icon = '✅' if status == 'TARGET_HIT' else ('❌' if status == 'STOP_LOSS' else '─')
        g_pnl = pd.to_numeric(grp['pnl'], errors='coerce').fillna(0)
        print(f"  {icon} {status:<16}: {len(grp):>3}   "
              f"avg {grp['pct'].mean():>+.1f}%   "
              f"total ₹{g_pnl.sum():>+,.0f}")

    # ── By stock ──
    print(f"\n  📌  BY STOCK  (best → worst PnL)")
    print(f"  {'─'*52}")
    print(f"  {'Stock':<13} {'Sigs':>5} {'Win%':>7} {'PF':>6} "
          f"{'AvgHold':>8} {'Net PnL':>10}")
    print(f"  {'─'*52}")

    stock_rows = []
    for stk, grp in closed.groupby('stock'):
        tw  = len(grp); ww = grp['win'].sum()
        sp  = grp[grp['pnl'] > 0]['pnl'].sum()
        sl_ = abs(grp[grp['pnl'] < 0]['pnl'].sum())
        stock_rows.append({
            'stock':    stk,
            'sigs':     tw,
            'wr':       round(ww / tw * 100, 1),
            'pf':       round(sp / sl_ if sl_ > 0 else 999, 2),
            'avg_hold': round(grp['hold_days'].mean(), 1),
            'pnl':      round(sp - sl_)
        })
    for r in sorted(stock_rows, key=lambda x: x['pnl'], reverse=True):
        flag = '🏆' if r['pnl'] > 0 else '⚠️'
        print(f"  {flag} {r['stock']:<12} {r['sigs']:>5}   "
              f"{r['wr']:>6.1f}%  {r['pf']:>5.2f}  "
              f"{r['avg_hold']:>6.1f}d  ₹{r['pnl']:>+8,}")

    # ── Open ──
    if not open_c.empty:
        print(f"\n  🔓  STILL OPEN  ({len(open_c)})")
        print(f"  {'─'*52}")
        for _, r in open_c.iterrows():
            days_open = (datetime.now() - pd.to_datetime(r['signal_date'])).days
            print(f"  #{int(r['signal_id']):<3}  {r['stock']:<12} "
                  f"Entry ₹{float(r['entry']):,.2f}  "
                  f"TP ₹{float(r['target']):,.2f}  "
                  f"({days_open}d open)")

    # ── Score → Outcome Correlation ──────────────────────
    if len(closed) >= 5:
        print(f"\n  🎯  SCORE → OUTCOME CORRELATION")
        print(f"  {'─'*52}")
        print(f"  {'Score':>7} {'Signals':>8} {'Win%':>7} {'Avg PnL':>10}  Verdict")
        print(f"  {'─'*52}")
        for sc, grp in sorted(closed.groupby('score'), reverse=True):
            g_pnl = pd.to_numeric(grp['pnl'], errors='coerce').fillna(0)
            tw = len(grp); ww = grp['win'].sum()
            wr_sc = round(ww / tw * 100, 1)
            verdict = ('✅ Strong' if wr_sc >= 65
                       else '🟡 OK' if wr_sc >= 50
                       else '❌ Weak')
            print(f"  Score {int(sc):>2}   {tw:>7}   {wr_sc:>6.1f}%  "
                  f"₹{g_pnl.mean():>+8,.0f}  {verdict}")
        print(f"\n  Insight: Scores ≥ 8 perform best.")
        print(f"  (Needs 20+ trades for statistical significance)")
    else:
        print(f"\n  🎯  SCORE CORRELATION  — need 5+ closed trades")

    # ── Market Regime Analysis ────────────────────────────
    if 'market_regime' in closed.columns:
        regimes = closed[closed['market_regime'].notna() &
                         (closed['market_regime'] != 'UNKNOWN')]
        if not regimes.empty:
            print(f"\n  🌍  PF BY MARKET REGIME")
            print(f"  {'─'*52}")
            for regime, grp in regimes.groupby('market_regime'):
                g_pnl = pd.to_numeric(grp['pnl'], errors='coerce').fillna(0)
                gp_r  = g_pnl[g_pnl > 0].sum()
                gl_r  = abs(g_pnl[g_pnl < 0].sum())
                pf_r  = round(gp_r / gl_r if gl_r > 0 else 999, 2)
                icon  = {'BULL': '🐂', 'BEAR': '🐻', 'SIDEWAYS': '↔️'}.get(regime, '─')
                print(f"  {icon}  {regime:<10}  {len(grp):>3} signals   PF {pf_r}")
            print(f"\n  Insight: Compare BULL vs BEAR after 6 months.")

    # ── AI Suggestions (rule-based, read-only) ─────────────
    print(f"\n  🤖  AI SUGGESTIONS  (read-only — you decide)")
    print(f"  {'─'*52}")
    suggestions = []

    for stk, grp in closed.groupby('stock'):
        g_pnl = pd.to_numeric(grp['pnl'], errors='coerce').fillna(0)
        tw = len(grp); ww = grp['win'].sum()
        sp = g_pnl[g_pnl > 0].sum()
        sl_ = abs(g_pnl[g_pnl < 0].sum())
        pf_stk = round(sp / sl_ if sl_ > 0 else 999, 2)
        wr_stk = round(ww / tw * 100, 1)

        if tw >= 3 and pf_stk < 1.0:
            suggestions.append(
                f"  ⚠️  {stk:<13} PF {pf_stk} < 1.0 over {tw} trades. "
                f"Consider removing from watchlist."
            )
        elif tw >= 3 and pf_stk > 3.0:
            suggestions.append(
                f"  ✅  {stk:<13} PF {pf_stk} over {tw} trades. "
                f"Strong performer — keep priority."
            )
        if tw >= 3 and wr_stk < 40:
            suggestions.append(
                f"  ⚠️  {stk:<13} WR {wr_stk}% over {tw} trades. "
                f"Win rate too low — review entry conditions."
            )

    if suggestions:
        for s in suggestions:
            print(s)
    else:
        print(f"  ─  No strong signals yet. Need 3+ closed trades per stock.")

    print(f"\n  {'─'*52}")
    print(f"  Human approval required before any config changes.")
    print(f"  Edit config.py TICKERS list to act on suggestions.")
    print(f"\n{'═'*58}\n")


# ─────────────────────────────────────────────────────────
#  Indicators
# ─────────────────────────────────────────────────────────

def _ema(s, n):
    return s.ewm(span=n, adjust=False).mean()

def _atr(df, p=ATR_PERIOD):
    h, l, c = df['High'], df['Low'], df['Close']
    tr = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(p).mean()

def _rsi(s, p=14):
    d = s.diff()
    g = d.clip(lower=0).rolling(p).mean()
    l = (-d.clip(upper=0)).rolling(p).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))


# ─────────────────────────────────────────────────────────
#  Signal Logic  (identical to backtest — zero deviation)
# ─────────────────────────────────────────────────────────

def _drop_partial_candle(df: pd.DataFrame) -> pd.DataFrame:
    """
    Two scenarios handle చేస్తుంది:

    1. Market open (< 15:30 IST) → today's partial candle drop
    2. NaN Close (Yahoo delayed data) → trailing NaN rows drop

    Both cause EMA200 = NaN → all stocks EMA200 ❌, BB +999%
    """
    # ── Fix 1: Drop trailing NaN Close rows ──────────────
    # Yahoo Finance sometimes returns NaN for latest day (data not finalized)
    while len(df) > 0 and pd.isna(df['Close'].iloc[-1]):
        df = df.iloc[:-1]
    if df.empty:
        return df

    # ── Fix 2: Drop today's partial candle if market open ──
    import pytz
    IST       = pytz.timezone('Asia/Kolkata')
    now_ist   = datetime.now(IST)
    mkt_close = now_ist.replace(hour=15, minute=30, second=0, microsecond=0)
    try:
        last_day = df.index[-1].date()
    except Exception:
        last_day = pd.Timestamp(df.index[-1]).date()

    if last_day == now_ist.date() and now_ist < mkt_close:
        return df.iloc[:-1]   # drop partial candle

    return df


def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = _drop_partial_candle(df.copy())
    sma            = df['Close'].rolling(BB_PERIOD).mean()
    std            = df['Close'].rolling(BB_PERIOD).std()
    df['bb_lower'] = sma - BB_STD * std
    df['bb_upper'] = sma + BB_STD * std
    df['bb_mid']   = sma
    df['ema200']   = _ema(df['Close'], EMA_TREND)
    df['atr']      = _atr(df)
    df['rsi']      = _rsi(df['Close'])
    df['avg_vol']  = df['Volume'].rolling(20).mean()          # ← volume avg
    df['buy']  = (
        (df['Close'].shift(1) <= df['bb_lower'].shift(1)) &
        (df['Close']           >  df['bb_lower'])          &
        (df['Close']           >  df['ema200'])
    )
    df['sell'] = df['Close'] >= df['bb_upper']
    return df


# ─────────────────────────────────────────────────────────
#  Setup Score  (0–10)
#  How close is this stock to generating a BUY signal?
# ─────────────────────────────────────────────────────────

def setup_score(row: pd.Series, prev_row: pd.Series) -> tuple[int, list[str], list[str]]:
    """
    Setup Score (0–10) — how close to a BUY signal.

    Exact backtest condition:
      close_prev <= bb_lower_prev   AND
      close_today > bb_lower_today  AND
      close_today > ema200

    Score breakdown:
      +5  price > EMA200             (trend filter)
      +3  prev_close <= prev_bb_lower  (KEY condition — backtest match)
      +2  volume > avg_volume        (confirmation)
    ─────────────────────────────────────────
     10  = BUY signal firing right now
      8  = Prev candle touched BB lower, trend OK — watch today's close
      5–7 = Approaching
      <5  = Not ready
    """
    passed, failed = [], []
    score = 0

    price      = float(row['Close'])
    bb_lower   = float(row['bb_lower'])
    ema200     = float(row['ema200'])
    atr        = float(row['atr'])   if pd.notna(row['atr'])   else 0
    rsi        = float(row['rsi'])   if pd.notna(row['rsi'])   else 50
    volume     = float(row.get('Volume',  0))   if pd.notna(row.get('Volume',  0))   else 0
    avg_vol    = float(row.get('avg_vol', 0))   if pd.notna(row.get('avg_vol', 0))   else 0

    prev_close = float(prev_row['Close'])
    prev_bbl   = float(prev_row['bb_lower']) if pd.notna(prev_row.get('bb_lower', None)) else bb_lower

    bb_dist_pct  = (price - bb_lower) / bb_lower * 100 if bb_lower > 0 else 999
    prev_gap_pct = (prev_close - prev_bbl) / prev_bbl * 100 if prev_bbl > 0 else 999

    # ── Check 1: Trend filter  +5 ──────────────────────────
    if price > ema200:
        score += 5
        passed.append(f"Above EMA200  +{round((price-ema200)/ema200*100,1)}%  (+5)")
    else:
        failed.append(f"Below EMA200  -{round((ema200-price)/ema200*100,1)}%  — downtrend  (0)")

    # ── Check 2: KEY backtest condition  +3 ────────────────
    # Exact match: prev_close <= prev_bb_lower  (backtest entry logic)
    if prev_close <= prev_bbl:
        score += 3
        passed.append(
            f"Prev candle ≤ BB lower  "
            f"({prev_close:.1f} ≤ {prev_bbl:.1f})  (+3)  ← EXACT BACKTEST CONDITION"
        )
    elif prev_gap_pct < 1.0:
        score += 2
        passed.append(f"Prev candle within 1% of BB lower  (+{prev_gap_pct:+.1f}%)  (+2)  ← close")
    elif prev_gap_pct < 3.0:
        score += 1
        passed.append(f"Prev candle approaching BB lower  (+{prev_gap_pct:.1f}%)  (+1)")
    else:
        failed.append(f"Prev candle far from BB lower  (+{prev_gap_pct:.1f}%)  (0)")

    # ── Check 3: Volume confirmation  +2 ───────────────────
    if volume > 0 and avg_vol > 0 and volume > avg_vol:
        score += 2
        passed.append(f"Volume above avg  +{round((volume-avg_vol)/avg_vol*100,0):.0f}%  (+2)")
    elif volume > 0 and avg_vol > 0:
        failed.append(f"Volume below avg  {round((volume-avg_vol)/avg_vol*100,0):.0f}%  (0)")
    else:
        passed.append("Volume data unavailable  (0)")

    # ── Info: today's close vs BB lower (no score) ─────────
    if price > bb_lower:
        passed.append(f"Today close above BB lower  +{bb_dist_pct:.1f}%")
    else:
        failed.append(f"Today close below BB lower  {bb_dist_pct:.1f}%")

    # ── Info: RSI informational ─────────────────────────────
    if rsi < 35:
        passed.append(f"RSI oversold  {rsi:.0f}  ← extra confirmation")
    elif rsi > 65:
        failed.append(f"RSI overbought  {rsi:.0f}")
    else:
        passed.append(f"RSI neutral  {rsi:.0f}")

    score = min(score, 10)
    return score, passed, failed


# ─────────────────────────────────────────────────────────
#  Open Position Monitor
# ─────────────────────────────────────────────────────────

def monitor_open_positions(as_of_date: str = None, dry_run: bool = False):
    open_df = load_open()
    if open_df.empty:
        return

    print(f"\n  📂  Monitoring {len(open_df)} open position(s)...")
    print(f"  {'─'*54}")

    period = '5d' if not as_of_date else '3mo'
    for _, pos in open_df.iterrows():
        ticker = pos['stock']
        try:
            df = yf.download(ticker, period=period,
                             progress=False, auto_adjust=True)
            if df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            if as_of_date:
                df = df[df.index <= as_of_date]
            if df.empty:
                continue

            df2   = compute_signals(df)
            last  = df2.iloc[-1]
            price = float(last['Close'])
            sl    = float(pos['sl'])
            tp    = float(pos['target'])
            entry = float(pos['entry'])
            pct_now = (price - entry) / entry * 100

            reason = exit_price = None
            if price <= sl:
                reason, exit_price = 'STOP_LOSS',   sl
            elif price >= tp:
                reason, exit_price = 'TARGET_HIT',  tp
            elif bool(last.get('sell', False)):
                reason, exit_price = 'SELL_SIGNAL', price

            if reason:
                print(f"  🔔 {ticker.replace('.NS',''):<12} → {reason}")
                if not dry_run:
                    pnl, pct = close_trade(ticker, exit_price, reason)
                    if pnl is not None:
                        alert_exit(
                            stock=ticker.replace('.NS', ''), entry=entry,
                            exit_price=exit_price, pnl=pnl, pct=pct,
                            reason=reason, shares=int(pos['shares'])
                        )
            else:
                pnl_now = int(pos['shares']) * (price - entry)
                icon = "📈" if pnl_now > 0 else "📉"
                print(f"  {icon} {ticker.replace('.NS',''):<12} "
                      f"₹{entry:.1f} → ₹{price:.1f} "
                      f"({pct_now:+.1f}%)  "
                      f"SL ₹{sl:.1f}  TP ₹{tp:.1f}")

        except Exception as e:
            print(f"  ❌ {ticker}: {str(e)[:50]}")


# ─────────────────────────────────────────────────────────
#  Scanner — with rejection reasons + setup score
# ─────────────────────────────────────────────────────────

def scan_signals(as_of_date: str = None, dry_run: bool = False) -> tuple[list, list]:
    """
    Returns (signals_found, watchlist_rows).
    as_of_date: 'YYYY-MM-DD' for historical mode, None = today.
    """
    open_df     = load_open()
    open_stocks = set(open_df['stock'].tolist()) if not open_df.empty else set()
    open_count  = len(open_df)
    signals     = []
    watchlist   = []

    # ── Date label: market open అయినప్పుడు last EOD date use చేయి ──
    # (partial candle drop అవుతుంది, కాబట్టి label కూడా correct date అవ్వాలి)
    if as_of_date:
        date_label = as_of_date
    else:
        import pytz
        _IST      = pytz.timezone('Asia/Kolkata')
        _now      = datetime.now(_IST)
        _close    = _now.replace(hour=15, minute=30, second=0, microsecond=0)
        if _now < _close:
            # Market open — use yesterday's date as label
            _prev = _now - pd.Timedelta(days=1)
            # Skip weekends
            while _prev.weekday() >= 5:
                _prev -= pd.Timedelta(days=1)
            date_label = _prev.strftime('%Y-%m-%d')
        else:
            date_label = _now.strftime('%Y-%m-%d')

    mode_label = f"HISTORICAL — {as_of_date}" if as_of_date else "LIVE"

    print(f"\n  🔍  Scanning {len(TICKERS)} stocks  [{mode_label}]")
    print(f"  Using EOD date : {date_label}")
    print(f"  Open positions : {open_count} / {MAX_POS}")
    print(f"  {'─'*54}")

    for ticker in TICKERS:
        stock = ticker.replace('.NS', '')
        already_open = ticker in open_stocks
        max_reached  = open_count >= MAX_POS and not already_open

        try:
            # Historical mode needs more data fetched from further back
            fetch_period = '5y' if as_of_date else '2y'
            df = yf.download(ticker, period=fetch_period,
                             progress=False, auto_adjust=True)
            if df.empty or len(df) < 210:
                print(f"  ⚠️  {stock:<12} insufficient data")
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            # Historical mode: slice to that date
            if as_of_date:
                df = df[df.index <= as_of_date]
                if len(df) < 210:
                    print(f"  ⚠️  {stock:<12} not enough history before {as_of_date}")
                    continue

            df2  = compute_signals(df)
            last = df2.iloc[-1]
            prev = df2.iloc[-2]

            price = float(last['Close'])
            atr   = float(last['atr']) if pd.notna(last['atr']) else price * 0.02
            buy   = bool(last.get('buy', False))

            score, passed, failed = setup_score(last, prev)

            # ── Print per-stock block ──
            score_bar  = '█' * score + '░' * (10 - score)
            score_color= '✅' if score >= 8 else '🟡' if score >= 5 else '🔴'
            signal_icon= '🟢' if buy else '─ '

            print(f"\n  {signal_icon} {stock:<12} ₹{price:>8,.1f}   "
                  f"Score: {score:>2}/10  {score_bar}  {score_color}")

            # Passed checks
            for c in passed:
                print(f"      ✓  {c}")
            # Failed checks
            for c in failed:
                print(f"      ✗  {c}")

            # Already open / max reached note
            if already_open:
                print(f"      ↩️  Already in portfolio — skip")
            elif max_reached:
                print(f"      ⛔  Max positions reached — skip")

            # Watchlist row
            # Derive per-rule points using local variables (prev is df2.iloc[-2])
            _prev_close = float(prev['Close'])
            _prev_bbl   = float(prev['bb_lower']) if pd.notna(prev.get('bb_lower')) else float(last['bb_lower'])
            _prev_gap   = (_prev_close - _prev_bbl) / _prev_bbl * 100 if _prev_bbl > 0 else 999
            _volume     = float(last.get('Volume',  0)) if pd.notna(last.get('Volume',  0)) else 0
            _avg_vol    = float(last.get('avg_vol', 0)) if pd.notna(last.get('avg_vol', 0)) else 0

            _ema_pts = 5 if price > float(last['ema200']) else 0
            _bb_pts  = (3 if _prev_close <= _prev_bbl
                        else 2 if _prev_gap < 1.0
                        else 1 if _prev_gap < 3.0
                        else 0)
            _vol_pts = (2 if _volume > 0 and _avg_vol > 0 and _volume > _avg_vol else 0)

            watchlist.append({
                'Date':        date_label,
                'Stock':       stock,
                'Price':       round(price, 2),
                'Setup_Score': score,
                'EMA200':      '✅' if price > float(last['ema200']) else '❌',
                'BB_Dist%':    round(
                    (price - float(last['bb_lower'])) / float(last['bb_lower']) * 100, 1
                ) if float(last['bb_lower']) > 0 else 999,
                'RSI':         round(float(last['rsi']), 1) if pd.notna(last['rsi']) else '-',
                'Signal':      '✅ BUY' if buy else '─',
                'pts_ema':     _ema_pts,
                'pts_bb':      _bb_pts,
                'pts_vol':     _vol_pts,
                'prev_gap_pct': round(_prev_gap, 1),
            })

            # ── Handle BUY signal ──
            if buy and not already_open and not max_reached and atr > 0:
                sl       = price - ATR_SL * atr
                target   = price + ATR_TP * atr
                risk_per = price - sl
                closed   = load_closed()
                equity   = CAPITAL + (closed['pnl'].sum() if not closed.empty else 0)
                risk_amt = equity * RISK_PCT
                shares   = int(risk_amt / risk_per) if risk_per > 0 else 0

                if shares <= 0:
                    print(f"      ⚠️  Signal ✅ but position size = 0")
                    continue

                rr = round((target - price) / risk_per, 2)
                signals.append({
                    'ticker': ticker, 'stock': stock, 'price': price,
                    'sl': round(sl, 2), 'target': round(target, 2),
                    'atr': round(atr, 4), 'shares': shares,
                    'risk_amt': round(risk_amt, 2), 'rr': rr,
                    'date': date_label
                })
                open_count += 1

                if not dry_run and not as_of_date:
                    open_trade(ticker, price, sl, target, shares, risk_amt, atr)
                    save_recommendation(stock, score, price, sl, target, rr,
                                        passed=passed, failed=failed)
                    alert_buy_signal(
                        stock=stock, price=price, sl=sl, target=target,
                        atr=atr, shares=shares, risk_amt=risk_amt
                    )

        except Exception as e:
            print(f"\n  ❌ {ticker}: {str(e)[:60]}")

    return signals, watchlist


# ─────────────────────────────────────────────────────────
#  Watchlist Writer
# ─────────────────────────────────────────────────────────

def save_watchlist(rows: list):
    if not rows:
        return
    df_new = pd.DataFrame(rows).sort_values('Setup_Score', ascending=False)

    # Append to existing watchlist
    if os.path.exists(WATCHLIST_FILE):
        df_old = pd.read_csv(WATCHLIST_FILE)
        today  = rows[0]['Date']
        df_old = df_old[df_old['Date'] != today]   # replace today's rows
        df_new = pd.concat([df_old, df_new], ignore_index=True)

    df_new.to_csv(WATCHLIST_FILE, index=False)


# ─────────────────────────────────────────────────────────
#  Logger
# ─────────────────────────────────────────────────────────

def _log(msg: str):
    ts   = datetime.now().strftime('%Y-%m-%d %H:%M')
    line = f"[{ts}] {msg}"
    print(line)
    try:
        with open(LOG_FILE, 'a') as f:
            f.write(line + '\n')
    except Exception:
        pass


# ─────────────────────────────────────────────────────────
#  Historical Mode Summary
# ─────────────────────────────────────────────────────────

def print_historical_summary(signals: list, date_str: str):
    print(f"\n  {'═'*54}")
    print(f"  📅  HISTORICAL TEST — {date_str}")
    print(f"  {'─'*54}")
    if signals:
        print(f"  🟢  {len(signals)} BUY signal(s) on {date_str}:")
        for s in signals:
            print(f"      {s['stock']:<12} ₹{s['price']:,.2f}  "
                  f"SL ₹{s['sl']:,.2f}  TP ₹{s['target']:,.2f}  "
                  f"RR 1:{s['rr']}")
        print(f"\n  ✅  Compare this with your backtest trade log.")
        print(f"      If entry prices match → pipeline validated!")
    else:
        print(f"  📭  No BUY signals on {date_str}.")
        print(f"      Check backtest — was there a trade around this date?")
    print(f"  {'═'*54}")


# ─────────────────────────────────────────────────────────
#  Watchlist Printer
# ─────────────────────────────────────────────────────────

def _load_yesterday_scores() -> dict:
    """watchlist.csv లో yesterday's scores return చేస్తుంది {stock: score}."""
    if not os.path.exists(WATCHLIST_FILE):
        return {}
    try:
        df  = pd.read_csv(WATCHLIST_FILE)
        df['Date'] = pd.to_datetime(df['Date'])
        dates = sorted(df['Date'].unique())
        if len(dates) < 2:
            return {}
        prev_date = dates[-2]           # second-last unique date
        prev = df[df['Date'] == prev_date]
        return dict(zip(prev['Stock'], prev['Setup_Score']))
    except Exception:
        return {}


def print_watchlist(rows: list):
    if not rows:
        return
    df        = pd.DataFrame(rows).sort_values('Setup_Score', ascending=False)
    yesterday = _load_yesterday_scores()

    print(f"\n  🗂️   WATCHLIST — Setup Scores")
    print(f"  {'─'*62}")
    print(f"  {'Stock':<12} {'Price':>8} {'Today':>6} {'Yday':>5} "
          f"{'Δ':>4} {'EMA200':>7} {'BB%':>6} {'RSI':>5}  Signal")
    print(f"  {'─'*62}")
    for _, r in df.iterrows():
        today  = int(r['Setup_Score'])
        prev   = yesterday.get(r['Stock'], None)
        bar    = '█' * today + '░' * (10 - today)

        if prev is not None:
            delta     = today - int(prev)
            delta_str = f"{delta:+d}"
            delta_icon = '↑' if delta > 0 else ('↓' if delta < 0 else '─')
        else:
            delta_str  = ' ─'
            delta_icon = ' '

        print(f"  {r['Stock']:<12} ₹{r['Price']:>7,.1f}  "
              f"{today:>2}/10  {str(prev or '─'):>3}  "
              f"{delta_str:>3}{delta_icon}  "
              f"{r['EMA200']:>3}  {r['BB_Dist%']:>+5.1f}%  "
              f"{str(r['RSI']):>4}  {r['Signal']}")


# ─────────────────────────────────────────────────────────
#  Daily Log  — auto-append every run
# ─────────────────────────────────────────────────────────

DAILY_LOG_FILE = os.path.join(BASE_DIR, 'daily_log.csv')
DAILY_LOG_COLS = ['date', 'signals', 'open_trades', 'closed_trades', 'equity']

def append_daily_log(signals_count: int):
    """Run tarvata automatically call avutundi."""
    closed = load_closed()
    open_p = load_open()

    equity = CAPITAL
    if not closed.empty:
        equity = CAPITAL + closed['pnl'].sum()

    row = {
        'date':          datetime.now().strftime('%Y-%m-%d'),
        'signals':       signals_count,
        'open_trades':   len(open_p),
        'closed_trades': len(closed),
        'equity':        round(equity, 2)
    }

    if os.path.exists(DAILY_LOG_FILE):
        df = pd.read_csv(DAILY_LOG_FILE)
        # Same day run → update instead of duplicate
        if not df.empty and df.iloc[-1]['date'] == row['date']:
            df.iloc[-1] = row
        else:
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row], columns=DAILY_LOG_COLS)

    df.to_csv(DAILY_LOG_FILE, index=False)


def print_monthly_summary():
    """--monthly flag: month-end metrics from daily_log + closed trades."""
    if not os.path.exists(DAILY_LOG_FILE):
        print("  ⚠️  daily_log.csv not found. Run paper_trade.py daily first.")
        return

    dl  = pd.read_csv(DAILY_LOG_FILE)
    dl['date'] = pd.to_datetime(dl['date'])
    closed = load_closed()

    # Current month
    now   = datetime.now()
    month = now.strftime('%B %Y')
    dl_m  = dl[
        (dl['date'].dt.month == now.month) &
        (dl['date'].dt.year  == now.year)
    ]

    print(f"\n{'═'*54}")
    print(f"  📅  MONTHLY SUMMARY — {month}")
    print(f"{'═'*54}")

    # ── Daily log summary ──
    print(f"\n  📡  SCAN ACTIVITY")
    print(f"  {'─'*50}")
    print(f"  Days scanned     : {len(dl_m)}")
    print(f"  Total signals    : {int(dl_m['signals'].sum())}")
    print(f"  Avg signals/day  : {dl_m['signals'].mean():.1f}")
    print(f"  Peak open trades : {int(dl_m['open_trades'].max()) if not dl_m.empty else 0}")

    # Equity change
    if len(dl_m) >= 2:
        eq_start = dl_m.iloc[0]['equity']
        eq_end   = dl_m.iloc[-1]['equity']
        eq_chg   = eq_end - eq_start
        eq_pct   = eq_chg / eq_start * 100
        icon     = '📈' if eq_chg >= 0 else '📉'
        print(f"\n  {icon}  EQUITY")
        print(f"  {'─'*50}")
        print(f"  Month start      : ₹{eq_start:>12,.2f}")
        print(f"  Month end        : ₹{eq_end:>12,.2f}")
        print(f"  Change           : ₹{eq_chg:>+12,.2f}  ({eq_pct:+.2f}%)")

    # ── Closed trades this month ──
    if not closed.empty:
        closed['date_exit'] = pd.to_datetime(closed['date_exit'])
        closed_m = closed[
            (closed['date_exit'].dt.month == now.month) &
            (closed['date_exit'].dt.year  == now.year)
        ]
        if not closed_m.empty:
            t  = len(closed_m)
            w  = closed_m['win'].sum()
            gp = closed_m[closed_m['pnl'] > 0]['pnl'].sum()
            gl = abs(closed_m[closed_m['pnl'] < 0]['pnl'].sum())
            pf = round(gp / gl if gl > 0 else 999, 2)
            wr = round(w / t * 100, 1)
            pnl = round(gp - gl)

            wr_flag  = '✅' if wr  >= 55 else '⚠️'
            pf_flag  = '✅' if pf  >= 2  else '⚠️'
            pnl_flag = '✅' if pnl >= 0  else '❌'

            print(f"\n  📊  TRADE PERFORMANCE")
            print(f"  {'─'*50}")
            print(f"  Closed trades    : {t}  ({int(w)}W / {int(t-w)}L)")
            print(f"  Win Rate         : {wr}%  {wr_flag}")
            print(f"  Profit Factor    : {pf}  {pf_flag}")
            print(f"  Net PnL          : ₹{pnl:>+,.0f}  {pnl_flag}")
            print(f"  Gross Profit     : ₹{gp:>,.0f}")
            print(f"  Gross Loss       : ₹{gl:>,.0f}")

            # ── Verdict ──
            print(f"\n  🏁  MONTH-END VERDICT")
            print(f"  {'─'*50}")
            if wr >= 55 and pf >= 2.0 and pnl > 0:
                print(f"  ✅  STRONG — Consistent with backtest. Continue.")
            elif wr >= 50 and pf >= 1.5:
                print(f"  ⚠️   MODERATE — Edge present but weak. Monitor closely.")
            elif t < 5:
                print(f"  ⏳  TOO FEW TRADES ({t}) — Need more data. Continue scanning.")
            else:
                print(f"  ❌  WEAK — Live results diverging from backtest. Review strategy.")
        else:
            print(f"\n  ⏳  No closed trades this month yet.")
    else:
        print(f"\n  ⏳  No closed trades yet.")

    print(f"\n{'═'*54}\n")


# ─────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Paper Trade Scanner v2')
    parser.add_argument('--dry-run',  action='store_true',
                        help='Scan only — no trades logged, no Telegram')
    parser.add_argument('--status',   action='store_true',
                        help='Show dashboard only')
    parser.add_argument('--date',     type=str, default=None,
                        metavar='YYYY-MM-DD',
                        help='Historical mode: scan as-of this date')
    parser.add_argument('--monthly',  action='store_true',
                        help='Month-end summary: WR, PF, PnL, equity change')
    parser.add_argument('--analytics', action='store_true',
                        help='Recommendation analytics: best stocks, WR, PF by stock')
    parser.add_argument('--strategy',  action='store_true',
                        help='Show strategy DB: backtest + walk-forward + live stats')
    parser.add_argument('--stats',     action='store_true',
                        help='Show strategy_stats.csv latest snapshot')
    args = parser.parse_args()

    today   = datetime.now().strftime('%d %b %Y')
    is_hist = args.date is not None

    print(f"\n{'═'*56}")
    print(f"  📡  PAPER TRADE SCANNER v2   {today}")
    if is_hist:
        print(f"  📅  HISTORICAL MODE — {args.date}")
    if args.dry_run:
        print(f"  ⚠️   DRY-RUN — no files written")
    print(f"{'═'*56}")

    if args.status:
        print_dashboard()
        return

    if args.monthly:
        print_monthly_summary()
        return

    if args.analytics:
        print_rec_analytics()
        return

    if args.strategy:
        print(query_strategy())
        return

    if args.stats:
        print_strategy_stats()
        return

    # Monitor open positions
    monitor_open_positions(as_of_date=args.date, dry_run=args.dry_run)

    # Scan
    signals, watchlist = scan_signals(as_of_date=args.date, dry_run=args.dry_run)

    # Watchlist table
    print_watchlist(watchlist)

    # Save watchlist CSV (not in historical mode)
    if not is_hist and not args.dry_run:
        save_watchlist(watchlist)

    # Summary
    print(f"\n  {'─'*54}")
    if is_hist:
        print_historical_summary(signals, args.date)
    else:
        print(f"  📊  SCAN SUMMARY  —  {today}")
        print(f"  {'─'*54}")
        if signals:
            print(f"  🟢  {len(signals)} new BUY signal(s):")
            for s in signals:
                print(f"      {s['stock']:<12} ₹{s['price']:,.2f}  "
                      f"SL ₹{s['sl']:,.2f}  TP ₹{s['target']:,.2f}")
            if args.dry_run:
                print(f"\n  [DRY-RUN] Not saved.")
        else:
            print(f"  📭  No BUY signals today.")
            if not args.dry_run:
                alert_no_signals(today)

        # Daily Telegram summary
        if not args.dry_run:
            closed = load_closed()
            open_p = load_open()
            if not closed.empty:
                t  = len(closed); w = closed['win'].sum()
                gp = closed[closed['pnl'] > 0]['pnl'].sum()
                gl = abs(closed[closed['pnl'] < 0]['pnl'].sum())
                pf = round(gp / gl if gl > 0 else 999, 2)
                alert_daily_summary(
                    date=today, open_pos=len(open_p), total_trades=t,
                    win_rate=round(w / t * 100, 1),
                    total_pnl=round(gp - gl), pf=pf
                )

        print()
        print_dashboard()

    _log(f"Scan complete [{args.date or 'live'}]. Signals: {len(signals)}")

    # Daily log — auto-append (not in historical/dry-run mode)
    if not is_hist and not args.dry_run:
        append_daily_log(len(signals))
        track_outcomes()          # 5/10/20 day returns update
        update_strategy_db()      # Live stats → strategy_db.json sync
        update_strategy_stats()   # Daily CSV → strategy_stats.csv append


if __name__ == '__main__':
    main()
