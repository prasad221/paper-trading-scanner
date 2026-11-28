"""
Outcome Tracker + AI Explanation Engine
=========================================
1. track_outcomes()      — 5/10/20 day price returns after signal
2. explain_signal()      — Why was this stock selected?
3. update_strategy_db()  — Live stats → strategy_db.json sync

Usage (called automatically from paper_trade.py):
  from outcome_engine import track_outcomes, explain_signal
"""

import os, json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import REC_FILE, BASE_DIR

STRATEGY_DB = os.path.join(BASE_DIR, 'strategy_db.json')


# ─────────────────────────────────────────────────────────
#  1. OUTCOME TRACKING — 5 / 10 / 20 Day Returns
# ─────────────────────────────────────────────────────────

def track_outcomes():
    """
    రోజూ call అవుతుంది. recommendations.csv లో:
      - signal 5 days old   → price_5d, return_5d% fill చేస్తుంది
      - signal 10 days old  → price_10d, return_10d%
      - signal 20 days old  → price_20d, return_20d%

    ఇవి SL/TP independent — raw price movement చూపిస్తుంది.
    Future AI కి: "5d return > 5% signal lo 78% cases" ని learn చేయవచ్చు.
    """
    if not os.path.exists(REC_FILE):
        return

    df = pd.read_csv(REC_FILE)
    if df.empty:
        return

    # Ensure outcome columns exist
    for col in ['price_5d','return_5d','price_10d','return_10d','price_20d','return_20d']:
        if col not in df.columns:
            df[col] = ''

    df['signal_date'] = pd.to_datetime(df['signal_date'])
    today = datetime.now().date()
    updated = False

    for idx, row in df.iterrows():
        stock   = row['stock']
        entry   = pd.to_numeric(row['entry'], errors='coerce')
        sig_dt  = row['signal_date'].date()
        if pd.isna(entry) or entry <= 0:
            continue

        for days, price_col, ret_col in [
            (5,  'price_5d',  'return_5d'),
            (10, 'price_10d', 'return_10d'),
            (20, 'price_20d', 'return_20d'),
        ]:
            # Already filled — skip
            if pd.notna(df.at[idx, price_col]) and str(df.at[idx, price_col]) not in ('', 'nan'):
                continue

            target_date = sig_dt + timedelta(days=days)

            # Not enough days elapsed yet
            if today < target_date:
                continue

            # Fetch price at target date
            price = _get_price_on_date(stock + '.NS', target_date)
            if price is None:
                continue

            ret = round((price - entry) / entry * 100, 2)
            df.at[idx, price_col] = round(price, 2)
            df.at[idx, ret_col]   = ret
            updated = True

    if updated:
        df.to_csv(REC_FILE, index=False)
        print(f"  📊 Outcome tracking updated")


def _get_price_on_date(ticker: str, target_date) -> float | None:
    """target_date కి closest trading day price return చేస్తుంది."""
    try:
        import yfinance as yf
        start = target_date - timedelta(days=5)
        end   = target_date + timedelta(days=5)
        df    = yf.download(ticker, start=str(start), end=str(end),
                             progress=False, auto_adjust=True)
        if df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        # Closest date on or after target
        df.index = pd.to_datetime(df.index).date
        avail = [d for d in df.index if d >= target_date]
        if not avail:
            return None
        return float(df.loc[avail[0], 'Close'])
    except Exception:
        return None


# ─────────────────────────────────────────────────────────
#  2. AI EXPLANATION — Why was this stock selected?
# ─────────────────────────────────────────────────────────

def explain_signal(stock: str, price: float, score: int,
                   passed: list, failed: list,
                   rr: float, regime: str,
                   atr: float, entry: float,
                   sl: float, target: float) -> str:
    """
    Signal fire అయినప్పుడు human-readable explanation generate చేస్తుంది.

    Returns multi-line string — Telegram alert + recommendations.csv లో save అవుతుంది.
    """
    lines = [f"📋 WHY {stock} WAS SELECTED (Score {score}/10)"]
    lines.append("─" * 38)

    # Strategy conditions passed
    lines.append("✅ CONDITIONS MET:")
    for p in passed:
        lines.append(f"   • {p}")

    # What didn't qualify (informational)
    if failed:
        lines.append("⚠️  NOT MET (informational):")
        for f in failed:
            lines.append(f"   • {f}")

    lines.append("─" * 38)

    # Trade math
    risk_pct   = round((entry - sl) / entry * 100, 1)
    reward_pct = round((target - entry) / entry * 100, 1)
    lines.append(f"📐 TRADE MATH:")
    lines.append(f"   Entry  : ₹{entry:,.2f}")
    lines.append(f"   Stop   : ₹{sl:,.2f}   (-{risk_pct}%)")
    lines.append(f"   Target : ₹{target:,.2f}  (+{reward_pct}%)")
    lines.append(f"   RR     : 1:{rr}")
    lines.append(f"   ATR    : ₹{atr:.2f}")

    # Context
    regime_comment = {
        'BULL':     '🐂 BULL market — Strategy historically best',
        'SIDEWAYS': '↔️  SIDEWAYS — Moderate performance expected',
        'BEAR':     '🐻 BEAR market — Caution, lower PF historically',
        'UNKNOWN':  '─  Market regime unknown'
    }.get(regime, '─')

    lines.append(f"🌍 MARKET REGIME: {regime_comment}")

    # Strategy benchmark
    lines.append("─" * 38)
    lines.append("📊 STRATEGY BENCHMARK (Walk-Forward):")
    lines.append("   Win Rate : 62.5%  |  PF : 2.60")
    lines.append("   Avg Win  : +7.5%  |  Avg Loss : -4.8%")
    lines.append("   Expectancy: ₹+4,200/trade (estimated)")

    return "\n".join(lines)


def explain_signal_short(stock: str, score: int, passed: list,
                         regime: str, rr: float) -> str:
    """
    Telegram alert కి compact one-block explanation.
    """
    top_reasons = passed[:3]   # top 3 conditions
    reasons_txt = "\n".join(f"  ✓ {r}" for r in top_reasons)

    regime_icon = {'BULL':'🐂','BEAR':'🐻','SIDEWAYS':'↔️'}.get(regime,'─')

    return (
        f"🧠 <b>WHY SELECTED</b>\n"
        f"{reasons_txt}\n"
        f"{regime_icon} {regime}  |  Score {score}/10  |  RR 1:{rr}"
    )


# ─────────────────────────────────────────────────────────
#  3. STRATEGY STATS — Daily CSV (time-series)
# ─────────────────────────────────────────────────────────

STRATEGY_STATS_FILE = os.path.join(BASE_DIR, 'strategy_stats.csv')
STATS_COLS = [
    'date', 'strategy', 'market_regime',
    'total_signals', 'open_signals', 'closed_signals',
    'win_rate', 'profit_factor', 'expectancy',
    'avg_return_5d', 'avg_return_10d', 'avg_return_20d',
    'best_stock', 'worst_stock', 'note'
]


def update_strategy_stats():
    """
    Daily రాత్రి run అవుతుంది — recommendations.csv లేకపోయినా row create చేస్తుంది.
    """
    df = pd.read_csv(REC_FILE) if os.path.exists(REC_FILE) else pd.DataFrame()

    closed = df[df['status'] != 'OPEN'].copy() if not df.empty else pd.DataFrame()
    open_s = df[df['status'] == 'OPEN']       if not df.empty else pd.DataFrame()

    regime = (df.iloc[-1].get('market_regime', 'UNKNOWN')
              if not df.empty else 'UNKNOWN')

    if not df.empty:
        df['pnl'] = pd.to_numeric(df['pnl'], errors='coerce').fillna(0)

    t = len(closed); w = int(closed['pnl'].gt(0).sum()) if t > 0 else 0
    gp = closed[closed['pnl'] > 0]['pnl'].sum() if t > 0 else 0
    gl = abs(closed[closed['pnl'] < 0]['pnl'].sum()) if t > 0 else 0

    wr  = round(w / t * 100, 1) if t > 0 else None
    pf  = round(gp / gl, 2)     if gl > 0 else (999 if gp > 0 else None)
    exp = None
    if t > 0 and w > 0:
        avg_win  = closed[closed['pnl'] > 0]['pnl'].mean()
        avg_loss = abs(closed[closed['pnl'] < 0]['pnl'].mean()) if (t-w)>0 else 0
        exp = round(w/t * avg_win - (1-w/t) * avg_loss)

    def avg_ret(col):
        if df.empty or col not in df.columns: return None
        v = pd.to_numeric(df[col], errors='coerce').dropna()
        return round(v.mean(), 2) if len(v) > 0 else None

    best_stock = worst_stock = None
    if t >= 3 and 'stock' in closed.columns:
        per = closed.groupby('stock')['pnl'].sum()
        best_stock  = per.idxmax() if not per.empty else None
        worst_stock = per.idxmin() if not per.empty else None

    note = (f"Early stage — {t} closed trades" if t < 5
            else "✅ Strong" if pf and pf >= 2
            else "⚠️  Moderate" if pf and pf >= 1.5
            else "❌ Underperforming")

    row = {
        'date': datetime.now().strftime('%Y-%m-%d'),
        'strategy': 'BB_EMA200', 'market_regime': regime,
        'total_signals': len(df), 'open_signals': len(open_s),
        'closed_signals': t, 'win_rate': wr, 'profit_factor': pf,
        'expectancy': exp, 'avg_return_5d': avg_ret('return_5d'),
        'avg_return_10d': avg_ret('return_10d'),
        'avg_return_20d': avg_ret('return_20d'),
        'best_stock': best_stock, 'worst_stock': worst_stock, 'note': note
    }

    if os.path.exists(STRATEGY_STATS_FILE):
        stats_df = pd.read_csv(STRATEGY_STATS_FILE)
        stats_df = stats_df[stats_df['date'] != row['date']]
        stats_df = pd.concat([stats_df, pd.DataFrame([row])], ignore_index=True)
    else:
        stats_df = pd.DataFrame([row], columns=STATS_COLS)

    stats_df.to_csv(STRATEGY_STATS_FILE, index=False)
    print(f"  📈 Strategy stats updated → strategy_stats.csv")


def print_strategy_stats():
    """Terminal lo strategy_stats.csv summary print చేస్తుంది."""
    if not os.path.exists(STRATEGY_STATS_FILE):
        print("  strategy_stats.csv not found. Run daily scan first.")
        return

    df = pd.read_csv(STRATEGY_STATS_FILE)
    if df.empty:
        return

    def fmt(v, suffix=''):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return '─'
        return f"{v}{suffix}"

    latest = df.iloc[-1]
    print(f"\n{'═'*52}")
    print(f"  📊  STRATEGY STATS — {latest['strategy']}")
    print(f"{'═'*52}")
    print(f"  Date           : {latest['date']}")
    print(f"  Market Regime  : {fmt(latest.get('market_regime'))}")
    print(f"  Total Signals  : {fmt(latest['total_signals'])}")
    print(f"  Closed Trades  : {fmt(latest['closed_signals'])}")
    print(f"  Win Rate       : {fmt(latest.get('win_rate'), '%')}")
    print(f"  Profit Factor  : {fmt(latest.get('profit_factor'))}")
    print(f"  Expectancy     : ₹{fmt(latest.get('expectancy'))}/trade")
    print(f"  Avg 5d Return  : {fmt(latest.get('avg_return_5d'), '%')}")
    print(f"  Avg 10d Return : {fmt(latest.get('avg_return_10d'), '%')}")
    print(f"  Avg 20d Return : {fmt(latest.get('avg_return_20d'), '%')}")
    print(f"  Best Stock     : {fmt(latest.get('best_stock'))}")
    print(f"  Worst Stock    : {fmt(latest.get('worst_stock'))}")
    print(f"  Note           : {fmt(latest.get('note'))}")
    print(f"\n{'═'*52}\n")


def update_strategy_db():
    """
    Live trades → strategy_db.json ki sync చేస్తుంది.
    Paper trading results backtest తో compare చేయడానికి.
    """
    if not os.path.exists(STRATEGY_DB):
        return
    if not os.path.exists(REC_FILE):
        return

    df = pd.read_csv(REC_FILE)
    closed = df[df['status'] != 'OPEN'].copy()

    with open(STRATEGY_DB, 'r') as f:
        db = json.load(f)

    live = db['strategy']['live']
    live['last_updated'] = datetime.now().strftime('%Y-%m-%d')

    if closed.empty:
        live['trades']        = 0
        live['win_rate']      = None
        live['profit_factor'] = None
        live['expectancy']    = None
    else:
        closed['pnl'] = pd.to_numeric(closed['pnl'], errors='coerce').fillna(0)
        t  = len(closed); w = closed['pnl'].gt(0).sum()
        gp = closed[closed['pnl'] > 0]['pnl'].sum()
        gl = abs(closed[closed['pnl'] < 0]['pnl'].sum())
        wr = w / t
        pf = round(gp / gl if gl > 0 else 999, 2)

        avg_win  = closed[closed['pnl'] > 0]['pnl'].mean() if w > 0 else 0
        avg_loss = abs(closed[closed['pnl'] < 0]['pnl'].mean()) if (t-w) > 0 else 0
        exp      = round(wr * avg_win - (1-wr) * avg_loss)

        live['trades']        = int(t)
        live['win_rate']      = round(wr * 100, 1)
        live['profit_factor'] = pf
        live['expectancy']    = exp

        # Verdict
        if t < 10:
            live['note'] = f"Only {t} trades — need 30+ for significance"
        elif pf >= 2 and wr >= 0.55:
            live['note'] = "✅ STRONG — consistent with backtest"
        elif pf >= 1.5:
            live['note'] = "⚠️  MODERATE — collect more data"
        else:
            live['note'] = "❌ UNDERPERFORMING — review needed"

    with open(STRATEGY_DB, 'w') as f:
        json.dump(db, f, indent=2)


# ─────────────────────────────────────────────────────────
#  4. QUERY STRATEGY DB — Bot answers "how does this work?"
# ─────────────────────────────────────────────────────────

def query_strategy(question: str = '') -> str:
    """
    User: "Ee strategy lo win rate enti?"
    Returns human-readable answer from strategy_db.json.
    """
    if not os.path.exists(STRATEGY_DB):
        return "Strategy DB not found."

    with open(STRATEGY_DB, 'r') as f:
        db = json.load(f)

    s  = db['strategy']
    bt = s['backtest']
    wf = s['walk_forward']
    lv = s['live']

    return (
        f"📊 {s['name']}\n"
        f"{'─'*40}\n"
        f"🔬 BACKTEST ({bt['period'][:4]}–{bt['period'][-4:]}):\n"
        f"   Trades: {bt['trades']}  |  WR: {bt['win_rate']}%\n"
        f"   PF: {bt['profit_factor']}  |  Sharpe: {bt['sharpe']}\n"
        f"\n"
        f"🔭 WALK-FORWARD ({wf['period'][:4]}–{wf['period'][-4:]}):\n"
        f"   Trades: {wf['trades']}  |  WR: {wf['win_rate']}%\n"
        f"   PF: {wf['profit_factor']}  |  Sharpe: {wf['sharpe']}\n"
        f"   Verdict: {wf['verdict']}\n"
        f"\n"
        f"📡 LIVE (from {lv['start_date']}):\n"
        f"   Trades: {lv['trades']}  |  WR: {lv.get('win_rate','─')}\n"
        f"   PF: {lv.get('profit_factor','─')}  |  Expectancy: ₹{lv.get('expectancy','─')}\n"
        f"   Note: {lv.get('note','Collecting data')}\n"
        f"{'─'*40}\n"
        f"Entry:  prev_close ≤ BB_lower AND bounce AND above EMA200\n"
        f"SL:     entry - 2 × ATR\n"
        f"TP:     entry + 4 × ATR  (RR 1:2)"
    )


# ─────────────────────────────────────────────────────────
#  CLI Test
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n--- Strategy DB Query ---")
    print(query_strategy())

    print("\n--- Outcome Tracking ---")
    track_outcomes()

    print("\n--- Strategy DB Sync ---")
    update_strategy_db()
    print("Done.")
