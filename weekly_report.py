"""
Weekly Trading Report — Every Friday
======================================
Run manually or schedule via cron:
    0 18 * * 5  cd /path/to/algo_trading && .venv-1/bin/python weekly_report.py

Output:
  - Console summary
  - weekly_reports/week_YYYY_WNN.txt  (plain text, archivable)
  - weekly_reports/latest.txt         (always overwritten — easy to check)
"""

import os, sys, math
from datetime import datetime, timedelta

import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
TRADES_FILE   = os.path.join(BASE_DIR, 'paper_trades.csv')
OPEN_FILE     = os.path.join(BASE_DIR, 'open_positions.csv')
REC_FILE      = os.path.join(BASE_DIR, 'recommendations.csv')
BT_INSAMPLE   = os.path.join(BASE_DIR, 'backtest_reports', 'insample_per_stock.csv')
REPORT_DIR    = os.path.join(BASE_DIR, 'weekly_reports')
os.makedirs(REPORT_DIR, exist_ok=True)

# ── Backtest PF baseline (from improved_backtest.py insample run) ─────────────
BACKTEST_PF = {
    'TITAN':      3.78, 'M&M':        3.03, 'NTPC':       2.75,
    'WIPRO':      2.67, 'TECHM':      2.54, 'BPCL':       2.50,
    'TCS':        2.49, 'SUNPHARMA':  2.29, 'POWERGRID':  2.28,
    'INFY':       2.27, 'APOLLOHOSP': 2.22, 'HCLTECH':    2.03,
    'BAJAJ-AUTO': 1.98, 'ASIANPAINT': 1.82, 'ADANIPORTS': 1.78,
    'AXISBANK':   1.77, 'RELIANCE':   1.67, 'SBIN':       1.64,
    'ICICIBANK':  1.63, 'LT':         1.47, 'HINDUNILVR': 1.39,
    'KOTAKBANK':  1.28, 'HDFCBANK':   1.26, 'MARUTI':     1.13,
    'TMPV':       0.91,
}


# ── Helpers ───────────────────────────────────────────────────────────────────
def safe_read(path):
    if os.path.exists(path):
        df = pd.read_csv(path)
        return df
    return pd.DataFrame()


def week_number():
    """Return (year, week_number) using ISO calendar."""
    today = datetime.today()
    iso   = today.isocalendar()
    return iso[0], iso[1]


def week_window(weeks_back=0):
    """Return (start, end) datetime for a given week offset."""
    today = datetime.today()
    # Monday of current week
    monday = today - timedelta(days=today.weekday())
    monday = monday - timedelta(weeks=weeks_back)
    monday = monday.replace(hour=0, minute=0, second=0, microsecond=0)
    friday = monday + timedelta(days=6)
    return monday, friday


def pf_from_trades(df):
    if df.empty or 'pnl' not in df.columns:
        return None
    wins   = df[df['pnl'] > 0]['pnl'].sum()
    losses = abs(df[df['pnl'] < 0]['pnl'].sum())
    return round(wins / losses, 2) if losses > 0 else None


def pf_badge(pf):
    if pf is None:   return "—"
    if pf >= 1.8:    return f"{pf} 🟢"
    if pf >= 1.3:    return f"{pf} 🟡"
    return               f"{pf} 🔴"


def decision_badge(bt_pf, live_pf, live_trades):
    if live_trades < 10:  return "⏳ Insufficient data"
    if live_pf is None:   return "⏳ No live data yet"
    if live_pf >= bt_pf * 0.7:
        return "✅ Keep"
    if live_pf >= bt_pf * 0.5:
        return "🟡 Review (underperforming)"
    return "🔴 Watchlist — decision after 30 trades"


# ── Core Report Builder ───────────────────────────────────────────────────────
def build_report(weeks_back=0):
    year, wk = week_number()
    wk -= weeks_back
    start, end = week_window(weeks_back)

    trades_all = safe_read(TRADES_FILE)
    open_pos   = safe_read(OPEN_FILE)
    recs_all   = safe_read(REC_FILE)

    # ── Parse dates ──────────────────────────────────────────────────────────
    if not trades_all.empty:
        trades_all['date_exit'] = pd.to_datetime(trades_all['date_exit'], errors='coerce')
        trades_all['date_entry'] = pd.to_datetime(trades_all['date_entry'], errors='coerce')

    if not recs_all.empty:
        recs_all['signal_date'] = pd.to_datetime(recs_all['signal_date'], errors='coerce')

    # ── This week's slices ────────────────────────────────────────────────────
    week_closed = pd.DataFrame()
    week_signals = pd.DataFrame()

    if not trades_all.empty:
        week_closed = trades_all[
            (trades_all['date_exit'] >= start) & (trades_all['date_exit'] <= end)
        ]

    if not recs_all.empty:
        week_signals = recs_all[
            (recs_all['signal_date'] >= start) & (recs_all['signal_date'] <= end)
        ]

    # ── All-time stats ────────────────────────────────────────────────────────
    all_closed = trades_all[trades_all['reason'].notna()] if not trades_all.empty else pd.DataFrame()
    total_closed   = len(all_closed)
    total_signals  = len(recs_all) if not recs_all.empty else 0

    # ── This-week stats ───────────────────────────────────────────────────────
    n_signals = len(week_signals)
    n_closed  = len(week_closed)

    if not week_closed.empty and 'win' in week_closed.columns:
        wr_pct = round(week_closed['win'].mean() * 100, 1)
        pf_wk  = pf_from_trades(week_closed)
    else:
        wr_pct, pf_wk = None, None

    # Best / Worst this week
    best_stock = worst_stock = "—"
    if not week_closed.empty and 'pct' in week_closed.columns:
        idx_best  = week_closed['pct'].idxmax()
        idx_worst = week_closed['pct'].idxmin()
        best_stock  = f"{week_closed.loc[idx_best, 'stock'].replace('.NS','')}  {week_closed.loc[idx_best, 'pct']:+.1f}%"
        worst_stock = f"{week_closed.loc[idx_worst, 'stock'].replace('.NS','')}  {week_closed.loc[idx_worst, 'pct']:+.1f}%"

    # ── All-time per-stock live stats ─────────────────────────────────────────
    stock_live = {}
    if not all_closed.empty and 'stock' in all_closed.columns:
        for stk, grp in all_closed.groupby('stock'):
            name = stk.replace('.NS', '')
            live_pf = pf_from_trades(grp)
            stock_live[name] = {
                'trades': len(grp),
                'wr':     round(grp['win'].mean() * 100, 1) if 'win' in grp.columns else None,
                'pf':     live_pf,
                'pnl':    round(grp['pnl'].sum(), 0),
            }

    # ── Build text ────────────────────────────────────────────────────────────
    lines = []
    sep   = "=" * 56

    lines += [
        sep,
        f"  📊  WEEKLY TRADING REPORT",
        f"  Week {wk:02d} / {year}   ({start.strftime('%d %b')} – {end.strftime('%d %b %Y')})",
        sep,
        "",
        "  ── THIS WEEK ──────────────────────────────────────",
        f"  Signals generated  : {n_signals}",
        f"  Trades closed      : {n_closed}",
        f"  Win Rate           : {f'{wr_pct}%' if wr_pct is not None else '—'}",
        f"  Profit Factor      : {pf_badge(pf_wk)}",
        f"  Best stock         : {best_stock}",
        f"  Worst stock        : {worst_stock}",
        "",
    ]

    # Open positions
    lines.append("  ── OPEN POSITIONS ─────────────────────────────────")
    if open_pos.empty:
        lines.append("  (none)")
    else:
        for _, row in open_pos.iterrows():
            stk    = str(row.get('stock', '?')).replace('.NS', '')
            entry  = row.get('entry', '?')
            target = row.get('target', '?')
            sl     = row.get('sl', '?')
            since  = str(row.get('date_entry', '?'))[:10]
            lines.append(f"  {stk:12}  Entry ₹{entry:,.0f}  SL ₹{sl:,.0f}  T ₹{target:,.0f}  (since {since})")
    lines.append("")

    # All-time summary
    lines += [
        "  ── ALL-TIME PROGRESS ──────────────────────────────",
        f"  Total signals      : {total_signals}",
        f"  Total closed trades: {total_closed}  {'✅' if total_closed >= 30 else f'(need {max(0, 30 - total_closed)} more for Phase 4)'}",
    ]
    if not all_closed.empty and 'win' in all_closed.columns:
        wr_all = round(all_closed['win'].mean() * 100, 1)
        pf_all = pf_from_trades(all_closed)
        lines += [
            f"  All-time Win Rate  : {wr_all}%",
            f"  All-time PF        : {pf_badge(pf_all)}",
            f"  All-time PnL       : ₹{all_closed['pnl'].sum():,.0f}",
        ]
    lines.append("")

    # 3-Month decision table
    lines += [
        "  ── 3-MONTH DECISION TABLE (Backtest vs Live) ───────",
        f"  {'Stock':<12}  {'BT PF':>6}  {'Live PF':>8}  {'Trades':>7}  Decision",
        f"  {'─'*12}  {'─'*6}  {'─'*8}  {'─'*7}  {'─'*24}",
    ]
    for stock, bt_pf in sorted(BACKTEST_PF.items(), key=lambda x: -x[1]):
        live = stock_live.get(stock, {})
        l_pf     = live.get('pf')
        l_trades = live.get('trades', 0)
        live_str = f"{l_pf:.2f}" if l_pf is not None else "—"
        dec      = decision_badge(bt_pf, l_pf, l_trades)
        lines.append(f"  {stock:<12}  {bt_pf:>6.2f}  {live_str:>8}  {l_trades:>7}  {dec}")
    lines.append("")

    # Footer rule
    lines += [
        "  ── PHASE TRACKER ──────────────────────────────────",
        f"  Phase 1 ✅  Build system",
        f"  Phase 2 ✅  Validate logic",
        f"  Phase 3 🔄  Expand to 25 stocks — collecting live data",
        f"  Phase 4     {'🔜 Need ' + str(max(0, 30 - total_closed)) + ' more closed trades' if total_closed < 30 else '✅ Ready — run Backtest vs Live comparison!'}",
        "",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        sep,
    ]

    return "\n".join(lines), year, wk


# ── Save & Print ─────────────────────────────────────────────────────────────
def run(weeks_back=0):
    report, year, wk = build_report(weeks_back)

    print(report)

    # Save to file
    fname   = f"week_{year}_W{wk:02d}.txt"
    fpath   = os.path.join(REPORT_DIR, fname)
    latest  = os.path.join(REPORT_DIR, "latest.txt")

    with open(fpath, 'w') as f:
        f.write(report)
    with open(latest, 'w') as f:
        f.write(report)

    print(f"\n  💾 Saved → weekly_reports/{fname}")
    print(f"  💾 Saved → weekly_reports/latest.txt")


if __name__ == '__main__':
    # Pass --last to see previous week's report
    weeks_back = 1 if '--last' in sys.argv else 0
    run(weeks_back)
