"""
Trade Tracker — Virtual P&L Log + Live Dashboard
==================================================
Closed trades ni CSV lo save chestundi.
Dashboard lo WR, PF, CAGR, Sharpe — real-time chustundi.
Broker API ledu — pure paper tracking.

Usage:
  python trade_tracker.py            → live dashboard
  python trade_tracker.py --export   → export to report.html
"""

import argparse
import os
from datetime import datetime, date

import pandas as pd
import numpy as np

from config import TRADES_FILE, OPEN_FILE, CAPITAL, BASE_DIR, REC_FILE


# ─────────────────────────────────────────────────────────
#  CSV Helpers
# ─────────────────────────────────────────────────────────

CLOSED_COLS = [
    'date_entry', 'date_exit', 'stock', 'entry', 'exit_price',
    'shares', 'pnl', 'pct', 'win', 'reason', 'risk_amt'
]

JOURNAL_FILE = os.path.join(BASE_DIR, 'trade_journal.csv')
JOURNAL_COLS = ['date', 'symbol', 'entry', 'exit', 'pnl', 'reason']

OPEN_COLS = [
    'date_entry', 'stock', 'entry', 'sl', 'target',
    'shares', 'risk_amt', 'atr'
]


def load_closed() -> pd.DataFrame:
    if os.path.exists(TRADES_FILE):
        df = pd.read_csv(TRADES_FILE)
        if not df.empty:
            df['date_entry'] = pd.to_datetime(df['date_entry'], format='mixed', dayfirst=False)
            df['date_exit']  = pd.to_datetime(df['date_exit'],  format='mixed', dayfirst=False)
        return df
    return pd.DataFrame(columns=CLOSED_COLS)


def load_open() -> pd.DataFrame:
    if os.path.exists(OPEN_FILE):
        df = pd.read_csv(OPEN_FILE)
        if not df.empty:
            df['date_entry'] = pd.to_datetime(df['date_entry'], format='mixed')
        return df
    return pd.DataFrame(columns=OPEN_COLS)

def save_closed(df: pd.DataFrame):
    df.to_csv(TRADES_FILE, index=False)


def save_open(df: pd.DataFrame):
    df.to_csv(OPEN_FILE, index=False)


# ─────────────────────────────────────────────────────────
#  Trade Entry / Exit — called from paper_trade.py
# ─────────────────────────────────────────────────────────

def open_trade(stock: str, entry: float, sl: float, target: float,
               shares: int, risk_amt: float, atr: float):
    """Add a new open position."""
    df = load_open()
    new_row = {
        'date_entry': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'stock':      stock,
        'entry':      round(entry, 2),
        'sl':         round(sl, 2),
        'target':     round(target, 2),
        'shares':     shares,
        'risk_amt':   round(risk_amt, 2),
        'atr':        round(atr, 4)
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_open(df)
    print(f"  📂 Position opened → {stock} @ ₹{entry:.2f}")


def close_trade(stock: str, exit_price: float, reason: str):
    """
    Close an open position.
    Moves it to closed trades CSV.
    Returns (pnl, pct) or (None, None) if not found.
    """
    open_df   = load_open()
    closed_df = load_closed()

    mask = open_df['stock'] == stock
    if not mask.any():
        print(f"  ⚠️  {stock} open positions lo kanapadaledu.")
        return None, None

    pos = open_df[mask].iloc[0]
    pnl = pos['shares'] * (exit_price - pos['entry'])
    pct = (exit_price - pos['entry']) / pos['entry'] * 100

    # ── Duplicate guard: same stock+entry+exit already in closed_df? ──────────
    if not closed_df.empty:
        already = (
            (closed_df['stock']      == stock) &
            (closed_df['entry']      == round(float(pos['entry']), 2)) &
            (closed_df['exit_price'] == round(exit_price, 2)) &
            (closed_df['reason']     == reason)
        )
        if already.any():
            print(f"  ⚠️  {stock} — duplicate close_trade call detected, skipping.")
            return None, None

    closed_row = {
        'date_entry':  pos['date_entry'],
        'date_exit':   datetime.now().strftime('%Y-%m-%d %H:%M'),
        'stock':       stock,
        'entry':       pos['entry'],
        'exit_price':  round(exit_price, 2),
        'shares':      pos['shares'],
        'pnl':         round(pnl, 2),
        'pct':         round(pct, 2),
        'win':         pnl > 0,
        'reason':      reason,
        'risk_amt':    round(float(pos.get('risk_amt', abs(pnl))), 2)
    }
    closed_df = pd.concat([closed_df, pd.DataFrame([closed_row])], ignore_index=True)
    save_closed(closed_df)

    # ── Write to trade_journal.csv ───────────────────────────
    journal_row = {
        'date':   datetime.now().strftime('%Y-%m-%d'),
        'symbol': stock.replace('.NS', ''),
        'entry':  round(float(pos['entry']), 2),
        'exit':   round(exit_price, 2),
        'pnl':    round(pnl, 2),
        'reason': reason          # TP Hit / SL Hit / SELL_SIGNAL
    }
    if os.path.exists(JOURNAL_FILE):
        jdf = pd.read_csv(JOURNAL_FILE)
    else:
        jdf = pd.DataFrame(columns=JOURNAL_COLS)
    jdf = pd.concat([jdf, pd.DataFrame([journal_row])], ignore_index=True)
    jdf.to_csv(JOURNAL_FILE, index=False)

    # ── Update recommendations.csv with outcome ──────────────
    if os.path.exists(REC_FILE):
        rdf  = pd.read_csv(REC_FILE)
        mask = (
            (rdf['stock']  == stock.replace('.NS', '')) &
            (rdf['status'] == 'OPEN')
        )
        if mask.any():
            idx = rdf[mask].index[-1]
            rdf.loc[idx, 'status']     = reason        # TARGET_HIT / STOP_LOSS / SELL_SIGNAL
            rdf.loc[idx, 'exit_price'] = round(exit_price, 2)
            rdf.loc[idx, 'pnl']        = round(pnl, 2)
            rdf.loc[idx, 'pct']        = round(pct, 2)
            try:
                signal_dt = pd.to_datetime(rdf.loc[idx, 'signal_date'])
                rdf.loc[idx, 'hold_days'] = (datetime.now() - signal_dt).days
            except Exception:
                rdf.loc[idx, 'hold_days'] = 0
            rdf.to_csv(REC_FILE, index=False)

    # Remove from open
    open_df = open_df[~mask].reset_index(drop=True)
    save_open(open_df)

    icon = "✅" if pnl > 0 else "❌"
    print(f"  {icon} Trade closed → {stock} @ ₹{exit_price:.2f}  P&L: ₹{pnl:+,.0f} ({pct:+.1f}%)")
    return pnl, pct


# ─────────────────────────────────────────────────────────
#  Metrics Calculator
# ─────────────────────────────────────────────────────────

def compute_metrics(df: pd.DataFrame, capital: float) -> dict:
    """Compute WR, PF, CAGR, Sharpe, MaxDD from closed trades."""
    if df.empty:
        return {}

    t  = len(df)
    w  = df['win'].sum()
    gp = df[df['pnl'] > 0]['pnl'].sum()
    gl = abs(df[df['pnl'] < 0]['pnl'].sum())
    pf = round(gp / gl if gl > 0 else 999.0, 2)

    # Equity curve from capital
    eq = pd.Series([capital] + list(capital + df['pnl'].cumsum()))
    final        = eq.iloc[-1]
    total_return = (final - capital) / capital

    # CAGR — use actual date range
    try:
        days  = (df['date_exit'].max() - df['date_entry'].min()).days
        years = max(days / 365.25, 1/365)
        cagr  = round(((1 + total_return) ** (1 / years) - 1) * 100, 1)
    except Exception:
        cagr = round(total_return * 100, 1)

    roll_max = eq.cummax()
    dd       = (eq - roll_max) / roll_max * 100
    max_dd   = round(dd.min(), 1)

    ret    = eq.pct_change().dropna()
    sharpe = round(ret.mean() / ret.std() * 252 ** 0.5, 2) if ret.std() > 0 else 0.0

    aw = round(df[df['pnl'] > 0]['pct'].mean(), 1)  if (df['pnl'] > 0).any() else 0.0
    al = round(df[df['pnl'] < 0]['pct'].mean(), 1)  if (df['pnl'] < 0).any() else 0.0

    avg_hold = 0
    try:
        df2 = df.copy()
        df2['date_entry'] = pd.to_datetime(df2['date_entry'])
        df2['date_exit']  = pd.to_datetime(df2['date_exit'])
        avg_hold = round((df2['date_exit'] - df2['date_entry']).dt.days.mean(), 1)
    except Exception:
        pass

    return {
        'trades': t, 'wins': int(w), 'losses': int(t - w),
        'win_rate': round(w / t * 100, 1),
        'pf': pf, 'cagr': cagr,
        'max_dd': max_dd, 'sharpe': sharpe,
        'avg_win': aw, 'avg_loss': al,
        'gross_profit': round(gp), 'gross_loss': round(gl),
        'total_pnl': round(gp - gl),
        'final_equity': round(final),
        'avg_hold_days': avg_hold
    }


# ─────────────────────────────────────────────────────────
#  Dashboard Printer
# ─────────────────────────────────────────────────────────

def _bar(value, max_val, width=20, fill='█', empty='░'):
    filled = int(round(value / max_val * width)) if max_val else 0
    filled = max(0, min(filled, width))
    return fill * filled + empty * (width - filled)


def print_dashboard():
    """Full terminal dashboard."""
    closed_df = load_closed()
    open_df   = load_open()
    now       = datetime.now().strftime('%d %b %Y  %H:%M')

    W  = 60
    print(f"\n{'═'*W}")
    print(f"  📊  PAPER TRADING DASHBOARD          {now}")
    print(f"{'═'*W}")

    # ── Open Positions ─────────────────────────────────────
    print(f"\n  🔓  OPEN POSITIONS  ({len(open_df)})")
    print(f"  {'─'*56}")
    if open_df.empty:
        print("  No open positions.")
    else:
        print(f"  {'Stock':<12} {'Entry':>8} {'SL':>8} {'Target':>8} "
              f"{'Shares':>7} {'Risk ₹':>8}")
        print(f"  {'─'*56}")
        for _, row in open_df.iterrows():
            print(f"  {row['stock'].replace('.NS',''):<12} "
                  f"₹{row['entry']:>7.2f} "
                  f"₹{row['sl']:>7.2f} "
                  f"₹{row['target']:>7.2f} "
                  f"{int(row['shares']):>7} "
                  f"₹{row['risk_amt']:>7.0f}")

    # ── Performance Metrics ────────────────────────────────
    print(f"\n  📈  PERFORMANCE METRICS")
    print(f"  {'─'*56}")

    if closed_df.empty:
        print("  No closed trades yet.")
        print(f"\n{'═'*W}\n")
        return

    m = compute_metrics(closed_df, CAPITAL)

    cagr_flag   = "✅" if m['cagr']   >= 8   else "⚠️ " if m['cagr']   >= 4  else "❌"
    wr_flag     = "✅" if m['win_rate']>= 55  else "⚠️ " if m['win_rate']>= 45 else "❌"
    pf_flag     = "✅" if m['pf']     >= 2.0  else "⚠️ " if m['pf']     >= 1.5 else "❌"
    sharpe_flag = "✅" if m['sharpe'] >= 1.0  else "⚠️ " if m['sharpe'] >= 0.5 else "❌"
    dd_flag     = "✅" if m['max_dd'] >= -10  else "⚠️ " if m['max_dd'] >= -20 else "❌"
    pnl_flag    = "✅" if m['total_pnl'] > 0  else "❌"

    print(f"  Total Trades   : {m['trades']}  "
          f"({m['wins']}W / {m['losses']}L)")
    print(f"  Win Rate       : {m['win_rate']:.1f}%  "
          f"{_bar(m['win_rate'],100)}  {wr_flag}")
    print(f"  Profit Factor  : {m['pf']}  {pf_flag}")
    print(f"  CAGR           : {m['cagr']}%  {cagr_flag}")
    print(f"  Max Drawdown   : {m['max_dd']}%  {dd_flag}")
    print(f"  Sharpe Ratio   : {m['sharpe']}  {sharpe_flag}")
    print(f"  Avg Win / Loss : +{m['avg_win']}% / {m['avg_loss']}%")
    print(f"  Avg Hold       : {m['avg_hold_days']} days")
    print(f"  {'─'*56}")
    print(f"  Gross Profit   : ₹{m['gross_profit']:>10,}")
    print(f"  Gross Loss     : ₹{m['gross_loss']:>10,}")
    print(f"  Net P&L        : ₹{m['total_pnl']:>+10,}  {pnl_flag}")
    print(f"  Final Equity   : ₹{m['final_equity']:>10,}  "
          f"(start ₹{CAPITAL:,})")

    # ── Recent Trades ──────────────────────────────────────
    recent = closed_df.tail(8)
    print(f"\n  🕐  RECENT TRADES  (last {len(recent)})")
    print(f"  {'─'*56}")
    print(f"  {'Stock':<11} {'Entry':>8} {'Exit':>8} {'P&L':>9} "
          f"{'%':>6}  {'Result'}")
    print(f"  {'─'*56}")
    for _, row in recent.iloc[::-1].iterrows():
        icon   = "✅" if row['win'] else "❌"
        reason = str(row.get('reason', ''))
        reason_short = {
            'STOP_LOSS':   'SL',
            'TARGET_HIT':  'TP',
            'SELL_SIGNAL': 'SIG'
        }.get(reason, reason[:3])
        print(f"  {str(row['stock']).replace('.NS',''):<11} "
              f"₹{float(row['entry']):>7.2f} "
              f"₹{float(row['exit_price']):>7.2f} "
              f"₹{float(row['pnl']):>+8,.0f} "
              f"{float(row['pct']):>+5.1f}%  "
              f"{icon} {reason_short}")

    # ── vs Backtest Benchmark ─────────────────────────────
    print(f"\n  🎯  vs BACKTEST BENCHMARK")
    print(f"  {'─'*56}")
    bench = {'wr': 67.3, 'pf': 3.21, 'sharpe': 2.16}
    wr_d  = round(m['win_rate'] - bench['wr'], 1)
    pf_d  = round(m['pf']      - bench['pf'], 2)
    sh_d  = round(m['sharpe']  - bench['sharpe'], 2)
    print(f"  {'Metric':<14} {'Backtest':>10} {'Live':>10} {'Delta':>8}")
    print(f"  {'─'*44}")
    print(f"  {'Win Rate':<14} {bench['wr']:>9.1f}% "
          f"{m['win_rate']:>9.1f}%  {wr_d:>+6.1f}%")
    print(f"  {'Profit Factor':<14} {bench['pf']:>10.2f} "
          f"{m['pf']:>10.2f}  {pf_d:>+7.2f}")
    print(f"  {'Sharpe':<14} {bench['sharpe']:>10.2f} "
          f"{m['sharpe']:>10.2f}  {sh_d:>+7.2f}")

    print(f"\n{'═'*W}\n")


# ─────────────────────────────────────────────────────────
#  HTML Export
# ─────────────────────────────────────────────────────────

def export_html():
    closed_df = load_closed()
    open_df   = load_open()
    m = compute_metrics(closed_df, CAPITAL) if not closed_df.empty else {}

    rows_closed = ""
    if not closed_df.empty:
        for _, row in closed_df.iloc[::-1].iterrows():
            color = "#30d158" if row['win'] else "#ff453a"
            rows_closed += (
                f"<tr>"
                f"<td>{str(row.get('date_exit',''))[:10]}</td>"
                f"<td><b>{str(row['stock']).replace('.NS','')}</b></td>"
                f"<td>₹{float(row['entry']):.2f}</td>"
                f"<td>₹{float(row['exit_price']):.2f}</td>"
                f"<td style='color:{color}'>₹{float(row['pnl']):+,.0f}</td>"
                f"<td style='color:{color}'>{float(row['pct']):+.1f}%</td>"
                f"<td>{row.get('reason','')}</td>"
                f"</tr>"
            )

    rows_open = ""
    if not open_df.empty:
        for _, row in open_df.iterrows():
            rows_open += (
                f"<tr>"
                f"<td>{str(row.get('date_entry',''))[:10]}</td>"
                f"<td><b>{str(row['stock']).replace('.NS','')}</b></td>"
                f"<td>₹{float(row['entry']):.2f}</td>"
                f"<td>₹{float(row['sl']):.2f}</td>"
                f"<td>₹{float(row['target']):.2f}</td>"
                f"<td>{int(row['shares'])}</td>"
                f"</tr>"
            )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Paper Trading Report</title>
<style>
  body  {{ font-family: -apple-system, sans-serif; background:#1c1c1e;
           color:#f2f2f7; margin:0; padding:24px; }}
  h1    {{ color:#0a84ff; font-size:22px; margin-bottom:4px; }}
  .sub  {{ color:#8e8e93; font-size:13px; margin-bottom:32px; }}
  .grid {{ display:grid; grid-template-columns:repeat(3,1fr);
           gap:16px; margin-bottom:32px; }}
  .card {{ background:#2c2c2e; border-radius:12px; padding:20px; }}
  .card .label {{ color:#8e8e93; font-size:11px; text-transform:uppercase;
                  letter-spacing:.5px; margin-bottom:8px; }}
  .card .value {{ font-size:28px; font-weight:700; }}
  .green{{ color:#30d158; }} .orange{{ color:#ff9f0a; }} .red{{ color:#ff453a; }}
  .blue {{ color:#0a84ff; }}
  table {{ width:100%; border-collapse:collapse; background:#2c2c2e;
           border-radius:12px; overflow:hidden; margin-bottom:32px; }}
  th    {{ background:#3a3a3c; padding:10px 14px; text-align:left;
           font-size:11px; color:#8e8e93; text-transform:uppercase; }}
  td    {{ padding:10px 14px; border-bottom:1px solid #3a3a3c;
           font-size:13px; }}
  tr:last-child td {{ border-bottom:none; }}
  h2    {{ font-size:16px; color:#f2f2f7; margin:24px 0 12px; }}
</style>
</head>
<body>
<h1>📊 Paper Trading Report</h1>
<div class="sub">Generated: {datetime.now().strftime('%d %b %Y  %H:%M')} &nbsp;|&nbsp;
Virtual Capital: ₹{CAPITAL:,}</div>

<div class="grid">
  <div class="card">
    <div class="label">Total Trades</div>
    <div class="value blue">{m.get('trades',0)}</div>
  </div>
  <div class="card">
    <div class="label">Win Rate</div>
    <div class="value {'green' if m.get('win_rate',0)>=55 else 'orange'}">{m.get('win_rate',0):.1f}%</div>
  </div>
  <div class="card">
    <div class="label">Profit Factor</div>
    <div class="value {'green' if m.get('pf',0)>=2 else 'orange'}">{m.get('pf',0)}</div>
  </div>
  <div class="card">
    <div class="label">CAGR</div>
    <div class="value {'green' if m.get('cagr',0)>=8 else 'orange'}">{m.get('cagr',0):.1f}%</div>
  </div>
  <div class="card">
    <div class="label">Max Drawdown</div>
    <div class="value {'green' if m.get('max_dd',0)>=-10 else 'orange'}">{m.get('max_dd',0):.1f}%</div>
  </div>
  <div class="card">
    <div class="label">Net P&amp;L</div>
    <div class="value {'green' if m.get('total_pnl',0)>=0 else 'red'}">
      ₹{m.get('total_pnl',0):+,}</div>
  </div>
</div>

<h2>🔓 Open Positions ({len(open_df)})</h2>
<table>
  <tr><th>Date</th><th>Stock</th><th>Entry</th>
      <th>Stop Loss</th><th>Target</th><th>Shares</th></tr>
  {rows_open if rows_open else '<tr><td colspan="6" style="color:#8e8e93">No open positions</td></tr>'}
</table>

<h2>📋 Closed Trades ({len(closed_df)})</h2>
<table>
  <tr><th>Exit Date</th><th>Stock</th><th>Entry</th>
      <th>Exit</th><th>P&amp;L</th><th>%</th><th>Reason</th></tr>
  {rows_closed if rows_closed else '<tr><td colspan="7" style="color:#8e8e93">No closed trades yet</td></tr>'}
</table>

</body></html>"""

    out = os.path.join(os.path.dirname(TRADES_FILE), 'paper_trade_report.html')
    with open(out, 'w') as f:
        f.write(html)
    print(f"  ✅ Report saved: {out}")
    return out


# ─────────────────────────────────────────────────────────
#  CLI Entry Point
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Paper Trade Tracker')
    parser.add_argument('--export', action='store_true',
                        help='Export HTML report')
    parser.add_argument('--close', nargs=3,
                        metavar=('STOCK', 'EXIT_PRICE', 'REASON'),
                        help='Manually close: --close TITAN 3850.5 STOP_LOSS')
    args = parser.parse_args()

    if args.close:
        stock, price, reason = args.close
        close_trade(stock + '.NS', float(price), reason)

    if args.export:
        path = export_html()
        try:
            import subprocess
            subprocess.run(['open', path])
        except Exception:
            pass
    else:
        print_dashboard()
