"""
Monthly Report Generator
=========================
recommendations.csv + daily_log.csv నుండి
HTML report generate చేస్తుంది.

Usage:
  python monthly_report.py              → current month report
  python monthly_report.py --month 2026-06  → specific month
  python monthly_report.py --all        → all-time summary

Output:
  reports/report_2026_06.html
"""

import argparse
import os
import sys
from datetime import datetime

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import REC_FILE, BASE_DIR, CAPITAL

REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
os.makedirs(REPORTS_DIR, exist_ok=True)

DAILY_LOG = os.path.join(BASE_DIR, 'daily_log.csv')


# ─────────────────────────────────────────────────────────
#  Data Loaders
# ─────────────────────────────────────────────────────────

def load_recs(month: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """recommendations.csv load + month filter. Returns (all_df, month_df)."""
    if not os.path.exists(REC_FILE):
        return pd.DataFrame(), pd.DataFrame()

    df = pd.read_csv(REC_FILE)
    if df.empty:
        return df, df

    df['signal_date'] = pd.to_datetime(df['signal_date'])
    df['pnl']        = pd.to_numeric(df['pnl'],        errors='coerce').fillna(0)
    df['pct']        = pd.to_numeric(df['pct'],        errors='coerce').fillna(0)
    df['hold_days']  = pd.to_numeric(df['hold_days'],  errors='coerce').fillna(0)
    df['score']      = pd.to_numeric(df['score'],      errors='coerce').fillna(0)
    df['win']        = df['pnl'] > 0

    if month:
        y, m   = int(month[:4]), int(month[5:7])
        df_m   = df[(df['signal_date'].dt.year == y) &
                    (df['signal_date'].dt.month == m)]
    else:
        now  = datetime.now()
        df_m = df[(df['signal_date'].dt.year == now.year) &
                  (df['signal_date'].dt.month == now.month)]

    return df, df_m


def load_daily(month: str | None = None) -> pd.DataFrame:
    if not os.path.exists(DAILY_LOG):
        return pd.DataFrame()
    dl = pd.read_csv(DAILY_LOG)
    if dl.empty:
        return dl
    dl['date'] = pd.to_datetime(dl['date'])
    if month:
        y, m = int(month[:4]), int(month[5:7])
        dl   = dl[(dl['date'].dt.year == y) & (dl['date'].dt.month == m)]
    else:
        now  = datetime.now()
        dl   = dl[(dl['date'].dt.year == now.year) &
                  (dl['date'].dt.month == now.month)]
    return dl


# ─────────────────────────────────────────────────────────
#  Metrics Calculator
# ─────────────────────────────────────────────────────────

def calc_metrics(closed: pd.DataFrame, capital: float = CAPITAL) -> dict:
    if closed.empty:
        return {}
    t  = len(closed)
    w  = closed['win'].sum()
    l  = t - w
    gp = closed[closed['pnl'] > 0]['pnl'].sum()
    gl = abs(closed[closed['pnl'] < 0]['pnl'].sum())
    wr = w / t
    lr = l / t
    avg_win_r  = closed[closed['pnl'] > 0]['pnl'].mean() if w > 0 else 0
    avg_loss_r = abs(closed[closed['pnl'] < 0]['pnl'].mean()) if l > 0 else 0

    # ── Expectancy = (WR × AvgWin₹) − (LR × AvgLoss₹) ──
    expectancy = round(wr * avg_win_r - lr * avg_loss_r, 0)

    # ── Max Drawdown from cumulative equity ──────────────
    eq = pd.Series([capital] + list(capital + closed.sort_values('signal_date')['pnl'].cumsum()))
    roll_max = eq.cummax()
    dd       = (eq - roll_max) / roll_max * 100
    max_dd   = round(dd.min(), 1)

    return {
        'trades':     t,
        'wins':       int(w),
        'losses':     int(l),
        'wr':         round(wr * 100, 1),
        'pf':         round(gp / gl if gl > 0 else 999, 2),
        'net_pnl':    round(gp - gl),
        'gross_win':  round(gp),
        'gross_loss': round(gl),
        'avg_win':    round(closed[closed['pnl']>0]['pct'].mean(), 1) if w > 0 else 0,
        'avg_loss':   round(closed[closed['pnl']<0]['pct'].mean(), 1) if l > 0 else 0,
        'avg_hold':   round(closed['hold_days'].mean(), 1),
        'expectancy': int(expectancy),
        'max_dd':     max_dd,
    }


# ─────────────────────────────────────────────────────────
#  Equity Curve from recommendations.csv
# ─────────────────────────────────────────────────────────

def build_equity_series(df_all: pd.DataFrame) -> list[dict]:
    """
    All closed trades chronologically sort → cumulative equity.
    Date axis = signal_date of closed trade.
    """
    closed = df_all[df_all['status'] != 'OPEN'].copy()
    if closed.empty:
        return [{'date': datetime.now().strftime('%Y-%m-%d'), 'equity': CAPITAL}]

    closed = closed.sort_values('signal_date')
    equity = CAPITAL
    points = [{'date': closed.iloc[0]['signal_date'].strftime('%Y-%m-%d'),
               'equity': CAPITAL}]
    for _, row in closed.iterrows():
        equity += row['pnl']
        points.append({
            'date':   row['signal_date'].strftime('%Y-%m-%d'),
            'equity': round(equity, 2)
        })
    return points


# ─────────────────────────────────────────────────────────
#  HTML Generator
# ─────────────────────────────────────────────────────────

def generate_html(month_label: str, df_all: pd.DataFrame,
                  df_month: pd.DataFrame, dl: pd.DataFrame) -> str:

    closed_all   = df_all[df_all['status'] != 'OPEN']   if not df_all.empty   else pd.DataFrame()
    closed_month = df_month[df_month['status'] != 'OPEN'] if not df_month.empty else pd.DataFrame()
    open_now     = df_all[df_all['status'] == 'OPEN']   if not df_all.empty   else pd.DataFrame()

    m     = calc_metrics(closed_month)
    m_all = calc_metrics(closed_all)

    # Equity series (all-time)
    eq_pts   = build_equity_series(df_all)
    eq_dates = [p['date'] for p in eq_pts]
    eq_vals  = [p['equity'] for p in eq_pts]
    eq_color = '#30d158' if (eq_vals[-1] if eq_vals else CAPITAL) >= CAPITAL else '#ff453a'

    # Per-stock table (month)
    stock_rows_html = ''
    if not closed_month.empty:
        for stk, grp in closed_month.groupby('stock'):
            tw = len(grp); ww = grp['win'].sum()
            sp = grp[grp['pnl'] > 0]['pnl'].sum()
            sl = abs(grp[grp['pnl'] < 0]['pnl'].sum())
            pf = round(sp / sl if sl > 0 else 999, 2)
            pnl_val = round(sp - sl)
            color   = '#30d158' if pnl_val >= 0 else '#ff453a'
            flag    = '🏆' if pnl_val > 0 else '⚠️'
            stock_rows_html += f"""
            <tr>
              <td>{flag} <b>{stk}</b></td>
              <td>{tw}</td>
              <td>{round(ww/tw*100,1)}%</td>
              <td>{pf}</td>
              <td style="color:{color}">₹{pnl_val:+,}</td>
            </tr>"""

    # Market regime table (all-time)
    regime_rows_html = ''
    if not closed_all.empty and 'market_regime' in closed_all.columns:
        for reg, grp in closed_all.groupby('market_regime'):
            if reg in ('', 'UNKNOWN'): continue
            gp = grp[grp['pnl'] > 0]['pnl'].sum()
            gl = abs(grp[grp['pnl'] < 0]['pnl'].sum())
            pf = round(gp / gl if gl > 0 else 999, 2)
            pf_col = '#30d158' if pf >= 2 else ('#ff9f0a' if pf >= 1 else '#ff453a')
            icons  = {'BULL':'🐂','BEAR':'🐻','SIDEWAYS':'↔️'}
            regime_rows_html += f"""
            <tr>
              <td>{icons.get(reg,'─')} {reg}</td>
              <td>{len(grp)}</td>
              <td>{round(grp['win'].mean()*100,1)}%</td>
              <td style="color:{pf_col}"><b>{pf}</b></td>
            </tr>"""

    # Score correlation (all-time, show warning if < 30)
    score_rows_html = ''
    score_warning   = ''
    if not closed_all.empty and len(closed_all) >= 5:
        for sc, grp in sorted(closed_all.groupby('score'), reverse=True):
            tw = len(grp); ww = grp['win'].sum()
            wr = round(ww / tw * 100, 1)
            avg_pnl = round(grp['pnl'].mean())
            col = '#30d158' if wr >= 65 else ('#ff9f0a' if wr >= 50 else '#ff453a')
            score_rows_html += f"""
            <tr>
              <td>Score {int(sc)}</td>
              <td>{tw}</td>
              <td style="color:{col}">{wr}%</td>
              <td>₹{avg_pnl:+,}</td>
            </tr>"""
        if len(closed_all) < 30:
            score_warning = f'<p style="color:#ff9f0a;font-size:12px">⚠️ Only {len(closed_all)} trades — need 30+ for statistical significance.</p>'

    # AI Suggestions
    ai_html = ''
    if not closed_all.empty:
        for stk, grp in closed_all.groupby('stock'):
            tw = len(grp); ww = grp['win'].sum()
            sp = grp[grp['pnl'] > 0]['pnl'].sum()
            sl = abs(grp[grp['pnl'] < 0]['pnl'].sum())
            pf_stk = round(sp / sl if sl > 0 else 999, 2)
            wr_stk = round(ww / tw * 100, 1)
            if tw >= 3 and pf_stk < 1.0:
                ai_html += f'<div class="suggestion warn">⚠️ <b>{stk}</b> — PF {pf_stk} &lt; 1.0 over {tw} trades. Consider removing from watchlist.</div>'
            elif tw >= 3 and pf_stk > 3.0:
                ai_html += f'<div class="suggestion good">✅ <b>{stk}</b> — PF {pf_stk} over {tw} trades. Strong performer — keep priority.</div>'
            if tw >= 3 and wr_stk < 40:
                ai_html += f'<div class="suggestion warn">⚠️ <b>{stk}</b> — WR {wr_stk}% over {tw} trades. Win rate too low — review entry.</div>'
    if not ai_html:
        ai_html = '<div style="color:#8e8e93;font-size:13px">─ No strong signals yet. Need 3+ closed trades per stock.</div>'

    # Open positions
    open_html = ''
    if not open_now.empty:
        for _, r in open_now.iterrows():
            days_open = (datetime.now() - r['signal_date']).days
            open_html += f"""
            <tr>
              <td>#{int(r['signal_id'])}</td>
              <td><b>{r['stock']}</b></td>
              <td>{r['signal_date'].strftime('%d %b')}</td>
              <td>₹{float(r['entry']):,.2f}</td>
              <td>₹{float(r['target']):,.2f}</td>
              <td>{days_open}d</td>
              <td><span style="color:{r.get('market_regime','') and '#ff9f0a'}">{r.get('market_regime','─')}</span></td>
            </tr>"""

    def kpi(label, value, color='#f2f2f7', sub=''):
        return f"""
        <div class="kpi">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value" style="color:{color}">{value}</div>
          {'<div class="kpi-sub">'+sub+'</div>' if sub else ''}
        </div>"""

    wr_col  = '#30d158' if m.get('wr', 0) >= 55 else '#ff9f0a'
    pf_col  = '#30d158' if m.get('pf', 0) >= 2  else '#ff9f0a'
    pnl_col = '#30d158' if m.get('net_pnl', 0) >= 0 else '#ff453a'
    eq_now  = round(eq_vals[-1]) if eq_vals else CAPITAL

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Paper Trading Report — {month_label}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif;
    background: #000; color: #f2f2f7;
    padding: 32px 24px; max-width: 1100px; margin: 0 auto;
  }}
  h1   {{ font-size:24px; font-weight:700; color:#0a84ff; }}
  h2   {{ font-size:14px; font-weight:600; color:#8e8e93;
          text-transform:uppercase; letter-spacing:.5px;
          margin: 28px 0 12px; }}
  .sub {{ color:#8e8e93; font-size:13px; margin-top:4px; margin-bottom:28px; }}

  .kpi-row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
               gap:12px; margin-bottom:8px; }}
  .kpi  {{ background:#1c1c1e; border-radius:12px; padding:18px 16px; }}
  .kpi-label {{ font-size:11px; color:#8e8e93;
                text-transform:uppercase; letter-spacing:.5px; }}
  .kpi-value {{ font-size:28px; font-weight:700; margin-top:6px; }}
  .kpi-sub   {{ font-size:11px; color:#636366; margin-top:4px; }}

  .card  {{ background:#1c1c1e; border-radius:14px; padding:20px; margin-bottom:16px; }}
  table  {{ width:100%; border-collapse:collapse; }}
  th     {{ font-size:11px; color:#636366; text-transform:uppercase;
            padding:8px 10px; text-align:left; border-bottom:1px solid #2c2c2e; }}
  td     {{ padding:10px; font-size:13px; border-bottom:1px solid #1c1c1e; }}
  tr:hover td {{ background:#2c2c2e20; }}

  .suggestion {{ padding:10px 14px; border-radius:8px; margin-bottom:8px;
                  font-size:13px; }}
  .suggestion.warn {{ background:#3a2e0040; border:1px solid #ff9f0a40; }}
  .suggestion.good {{ background:#1a3a1a40; border:1px solid #30d15840; }}

  .footer {{ margin-top:40px; color:#3a3a3c; font-size:11px; text-align:center; }}
  canvas  {{ max-height:260px; }}
</style>
</head>
<body>

<h1>📊 Paper Trading Report</h1>
<div class="sub">
  {month_label} &nbsp;·&nbsp;
  Virtual Capital ₹{CAPITAL:,} &nbsp;·&nbsp;
  Generated {datetime.now().strftime('%d %b %Y %H:%M')}
</div>

<!-- KPI Row: Month — Priority order: Expectancy > PF > MaxDD > WR > Net PnL -->
<h2>This Month — {month_label}</h2>
<div class="kpi-row">
  {kpi('① Expectancy',  f"₹{m.get('expectancy',0):+,}/trade",
       '#30d158' if m.get('expectancy',0) > 0 else '#ff453a',
       '(WR×AvgWin) − (LR×AvgLoss)')}
  {kpi('② Profit Factor', m.get('pf',0), pf_col,
       '> 2.0 = strong')}
  {kpi('③ Max Drawdown', f"{m.get('max_dd',0):.1f}%",
       '#30d158' if m.get('max_dd',0) >= -10 else '#ff9f0a',
       '< 10% = healthy')}
  {kpi('④ Win Rate', f"{m.get('wr',0):.1f}%", wr_col,
       f"{m.get('wins',0)}W / {m.get('losses',0)}L")}
  {kpi('⑤ Net P&L', f"₹{m.get('net_pnl',0):+,}", pnl_col)}
  {kpi('Signals', df_month.shape[0] if not df_month.empty else 0, '#0a84ff',
       f"Closed: {m.get('trades',0)}")}
  {kpi('Avg Hold', f"{m.get('avg_hold',0)} days")}
</div>

<!-- KPI Row: All-time -->
<h2>All-Time Summary</h2>
<div class="kpi-row">
  {kpi('Expectancy (all)', f"₹{m_all.get('expectancy',0):+,}",
       '#30d158' if m_all.get('expectancy',0) > 0 else '#ff453a', '/trade')}
  {kpi('PF (all)', m_all.get('pf',0), '#30d158' if m_all.get('pf',0)>=2 else '#ff9f0a')}
  {kpi('Max DD (all)', f"{m_all.get('max_dd',0):.1f}%",
       '#30d158' if m_all.get('max_dd',0)>=-10 else '#ff9f0a')}
  {kpi('WR (all)', f"{m_all.get('wr',0):.1f}%", '#30d158' if m_all.get('wr',0)>=50 else '#ff9f0a')}
  {kpi('Net P&L (all)', f"₹{m_all.get('net_pnl',0):+,}", '#30d158' if m_all.get('net_pnl',0)>=0 else '#ff453a')}
  {kpi('Current Equity', f"₹{eq_now:,}", eq_color)}
</div>

<!-- Equity Curve -->
<h2>📈 Equity Curve (All-time)</h2>
<div class="card">
  <canvas id="eqChart"></canvas>
</div>
<script>
new Chart(document.getElementById('eqChart'), {{
  type: 'line',
  data: {{
    labels: {eq_dates},
    datasets: [{{
      label: 'Equity',
      data: {eq_vals},
      borderColor: '{eq_color}',
      backgroundColor: '{eq_color}18',
      fill: true,
      tension: 0.3,
      pointRadius: 4,
      pointBackgroundColor: '{eq_color}',
    }},
    {{
      label: 'Start Capital',
      data: Array({len(eq_vals)}).fill({CAPITAL}),
      borderColor: '#48484a',
      borderDash: [4,4],
      pointRadius: 0,
      fill: false,
    }}]
  }},
  options: {{
    responsive: true,
    plugins: {{ legend: {{ labels: {{ color:'#8e8e93' }} }} }},
    scales: {{
      x: {{ ticks: {{ color:'#8e8e93' }}, grid: {{ color:'#2c2c2e' }} }},
      y: {{ ticks: {{ color:'#8e8e93', callback: v => '₹'+v.toLocaleString('en-IN') }},
             grid: {{ color:'#2c2c2e' }} }}
    }}
  }}
}});
</script>

<!-- Per-stock: This Month -->
{'<h2>📌 Per-Stock — ' + month_label + '</h2><div class="card"><table><tr><th>Stock</th><th>Trades</th><th>Win%</th><th>PF</th><th>Net PnL</th></tr>' + stock_rows_html + '</table></div>' if stock_rows_html else '<h2>📌 Per-Stock</h2><div class="card" style="color:#636366;font-size:13px">No closed trades this month yet.</div>'}

<!-- Open Positions -->
{'<h2>🔓 Open Positions (' + str(len(open_now)) + ')</h2><div class="card"><table><tr><th>#</th><th>Stock</th><th>Date</th><th>Entry</th><th>Target</th><th>Days</th><th>Regime</th></tr>' + open_html + '</table></div>' if open_html else ''}

<!-- Market Regime -->
<h2>🌍 PF by Market Regime</h2>
<div class="card">
{'<table><tr><th>Regime</th><th>Signals</th><th>Win%</th><th>PF</th></tr>' + regime_rows_html + '</table>' if regime_rows_html else '<span style="color:#636366;font-size:13px">No closed trades yet.</span>'}
</div>

<!-- Score Correlation -->
<h2>🎯 Score → Outcome Correlation</h2>
<div class="card">
{score_warning}
{'<table><tr><th>Score</th><th>Trades</th><th>Win%</th><th>Avg PnL</th></tr>' + score_rows_html + '</table>' if score_rows_html else '<span style="color:#636366;font-size:13px">Need 5+ closed trades to show correlation.</span>'}
</div>

<!-- Decision Rules -->
<h2>📏 July 10 Decision Checklist</h2>
<div class="card">

  <!-- Green / Yellow / Red Zone -->
  <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-bottom:20px">

    <div style="background:#1a3a1a;border:1px solid #30d15840;border-radius:10px;padding:16px">
      <div style="color:#30d158;font-weight:700;font-size:13px;margin-bottom:8px">🟢 GREEN — Continue</div>
      <div style="font-size:12px;color:#8e8e93;line-height:1.8">
        PF &gt; 2.0<br>Expectancy &gt; ₹2,000/trade<br>Max DD &lt; 10%<br>WR &gt; 50%
      </div>
    </div>

    <div style="background:#3a2e00;border:1px solid #ff9f0a40;border-radius:10px;padding:16px">
      <div style="color:#ff9f0a;font-weight:700;font-size:13px;margin-bottom:8px">🟡 YELLOW — More Data</div>
      <div style="font-size:12px;color:#8e8e93;line-height:1.8">
        PF 1.2 – 2.0<br>Expectancy &gt; ₹0<br>Not enough trades<br>Mixed signals
      </div>
    </div>

    <div style="background:#2a1a1a;border:1px solid #ff453a40;border-radius:10px;padding:16px">
      <div style="color:#ff453a;font-weight:700;font-size:13px;margin-bottom:8px">🔴 RED — Review</div>
      <div style="font-size:12px;color:#8e8e93;line-height:1.8">
        PF &lt; 1.0<br>Expectancy &lt; ₹0<br>Max DD &gt; 20%<br>3+ trades all losses
      </div>
    </div>

  </div>

  <!-- Checklist -->
  <div style="font-size:13px;color:#8e8e93;margin-bottom:12px;font-weight:600">
    July 10 Checklist
  </div>
  <table>
    <tr><th>Metric</th><th>Target</th><th>Current</th><th>Zone</th></tr>
    <tr>
      <td>① Expectancy</td>
      <td style="color:#30d158">&gt; ₹0/trade</td>
      <td style="color:{'#30d158' if m_all.get('expectancy',0)>0 else '#ff453a'}">
        ₹{m_all.get('expectancy',0):+,}
      </td>
      <td>{'🟢' if m_all.get('expectancy',0)>2000 else '🟡' if m_all.get('expectancy',0)>0 else '🔴'}</td>
    </tr>
    <tr>
      <td>② Profit Factor</td>
      <td style="color:#30d158">&gt; 1.5</td>
      <td style="color:{'#30d158' if m_all.get('pf',0)>=1.5 else '#ff9f0a' if m_all.get('pf',0)>=1.2 else '#ff453a'}">
        {m_all.get('pf','─')}
      </td>
      <td>{'🟢' if m_all.get('pf',0)>=2 else '🟡' if m_all.get('pf',0)>=1.2 else '🔴'}</td>
    </tr>
    <tr>
      <td>③ Max Drawdown</td>
      <td style="color:#30d158">&lt; 10%</td>
      <td style="color:{'#30d158' if m_all.get('max_dd',0)>=-10 else '#ff9f0a' if m_all.get('max_dd',0)>=-20 else '#ff453a'}">
        {m_all.get('max_dd',0):.1f}%
      </td>
      <td>{'🟢' if m_all.get('max_dd',0)>=-10 else '🟡' if m_all.get('max_dd',0)>=-20 else '🔴'}</td>
    </tr>
    <tr>
      <td>④ Win Rate</td>
      <td style="color:#30d158">&gt; 50%</td>
      <td style="color:{'#30d158' if m_all.get('wr',0)>=50 else '#ff9f0a' if m_all.get('wr',0)>=40 else '#ff453a'}">
        {m_all.get('wr','─')}%
      </td>
      <td>{'🟢' if m_all.get('wr',0)>=55 else '🟡' if m_all.get('wr',0)>=40 else '🔴'}</td>
    </tr>
    <tr>
      <td>Closed Trades</td>
      <td style="color:#30d158">≥ 3</td>
      <td style="color:{'#30d158' if m_all.get('trades',0)>=3 else '#ff9f0a'}">
        {m_all.get('trades',0)}
      </td>
      <td>{'🟢' if m_all.get('trades',0)>=5 else '🟡' if m_all.get('trades',0)>=3 else '⏳'}</td>
    </tr>
    <tr>
      <td>Market Regime</td>
      <td style="color:#30d158">≥ 1 identified</td>
      <td style="color:#8e8e93">See regime section ↓</td>
      <td>🌍</td>
    </tr>
  </table>

  <p style="color:#636366;font-size:12px;margin-top:14px">
    ⚠️ Small sample caution: Don't remove a stock after only 2–3 losses.<br>
    Minimum 3 closed trades per stock before any removal decision.<br>
    30+ trades needed for score correlation statistical significance.
  </p>
</div>

<!-- AI Suggestions -->
<h2>🤖 AI Suggestions <span style="font-size:11px;color:#636366;font-weight:400">read-only — human decides</span></h2>
<div class="card">
{ai_html}
<p style="color:#3a3a3c;font-size:11px;margin-top:12px">
  Human approval required. Edit config.py TICKERS to act on suggestions.
</p>
</div>

<div class="footer">
  Paper Trading System — No real money at risk &nbsp;·&nbsp;
  recommendations.csv: {len(df_all) if not df_all.empty else 0} signals total &nbsp;·&nbsp;
  {datetime.now().strftime('%d %b %Y %H:%M')}
</div>

</body>
</html>"""
    return html


# ─────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Monthly Report Generator')
    parser.add_argument('--month', type=str, default=None,
                        metavar='YYYY-MM',
                        help='Specific month (default: current)')
    parser.add_argument('--all',   action='store_true',
                        help='All-time report')
    args = parser.parse_args()

    if args.all:
        month_str   = None
        month_label = 'All-Time'
        fname       = 'report_all_time.html'
    else:
        month_str   = args.month or datetime.now().strftime('%Y-%m')
        month_label = datetime.strptime(month_str, '%Y-%m').strftime('%B %Y')
        fname       = f"report_{month_str.replace('-','_')}.html"

    df_all, df_month = load_recs(month_str if not args.all else None)
    dl               = load_daily(month_str if not args.all else None)

    if df_all.empty:
        print("⚠️  recommendations.csv not found or empty.")
        print("   Run paper_trade.py daily to collect data first.")
        return

    html    = generate_html(month_label, df_all, df_month, dl)
    outpath = os.path.join(REPORTS_DIR, fname)

    with open(outpath, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f"✅ Report saved: {outpath}")
    print(f"   Open in browser: open '{outpath}'")

    # Auto-open
    try:
        import subprocess
        subprocess.run(['open', outpath], check=False)
    except Exception:
        pass


if __name__ == '__main__':
    main()
