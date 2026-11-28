"""
Paper Trading Dashboard — Streamlit
=====================================
Run:  streamlit run dashboard.py

Shows:
  📊 Portfolio metrics (WR, PF, CAGR, Sharpe)
  📈 Equity curve
  🗂️  Watchlist + setup scores
  📋 Open positions
  📉 Monthly returns heatmap
  🕐 Trade log (closed trades)
"""

import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config      import CAPITAL, BASE_DIR, TRADES_FILE, OPEN_FILE
from trade_tracker import compute_metrics

WATCHLIST_FILE = os.path.join(BASE_DIR, 'watchlist.csv')

st.set_page_config(
    page_title='Paper Trading Dashboard',
    page_icon='📊',
    layout='wide',
    initial_sidebar_state='collapsed'
)

# ── Minimal dark-mode style ──────────────────────────────
st.markdown("""
<style>
  .metric-card {
    background: #1c1c1e; border-radius: 12px;
    padding: 20px 24px; margin-bottom: 8px;
  }
  .metric-label { color: #8e8e93; font-size: 12px;
                  text-transform: uppercase; letter-spacing: .5px; }
  .metric-value { font-size: 32px; font-weight: 700; margin-top: 4px; }
  .green  { color: #30d158; }
  .orange { color: #ff9f0a; }
  .red    { color: #ff453a; }
  .blue   { color: #0a84ff; }
  div[data-testid="stMetric"] { background:#1c1c1e; border-radius:10px; padding:16px; }
</style>
""", unsafe_allow_html=True)


# ── Loaders ──────────────────────────────────────────────

@st.cache_data(ttl=30)
def load_closed():
    if os.path.exists(TRADES_FILE):
        df = pd.read_csv(TRADES_FILE)
        if not df.empty:
            df['date_entry'] = pd.to_datetime(df['date_entry'], format='mixed', dayfirst=False)
            df['date_exit']  = pd.to_datetime(df['date_exit'],  format='mixed', dayfirst=False)
        return df
    return pd.DataFrame()

@st.cache_data(ttl=30)
def load_open():
    if os.path.exists(OPEN_FILE):
        df = pd.read_csv(OPEN_FILE)
        if not df.empty:
            df['date_entry'] = pd.to_datetime(df['date_entry'], format='mixed')
        return df
    return pd.DataFrame()

@st.cache_data(ttl=300)
def load_open_enriched():
    """open_positions.csv + live CMP → PnL%, R, Days, dist-to-TP/SL."""
    df = load_open()
    if df.empty:
        return df
    import yfinance as yf
    rows = []
    for _, pos in df.iterrows():
        row = pos.to_dict()
        try:
            hist = yf.Ticker(pos['stock']).history(period='2d')
            cmp  = round(float(hist['Close'].iloc[-1]), 2) if not hist.empty else None
        except Exception:
            cmp = None
        entry = float(pos['entry'])
        sl    = float(pos['sl'])
        tp    = float(pos['target'])
        row['cmp']         = cmp
        row['pnl_pct']     = round((cmp - entry) / entry * 100, 2)      if cmp else None
        row['r']           = round((cmp - entry) / (entry - sl), 2)     if cmp and entry != sl else None
        row['days']        = (pd.Timestamp.now() - pos['date_entry']).days
        row['dist_tp_pct'] = round((tp  - cmp)  / cmp * 100, 2)        if cmp else None
        row['dist_sl_pct'] = round((cmp - sl)   / cmp * 100, 2)        if cmp else None
        # TP progress: how far CMP has traveled from Entry toward TP (0%=entry, 100%=TP)
        row['tp_progress']  = round((cmp - entry) / (tp - entry) * 100, 1) if cmp and tp != entry else None
        # Target R: (TP - Entry) / (Entry - SL)
        row['target_r']     = round((tp - entry) / (entry - sl), 2)        if entry != sl else None
        rows.append(row)
    return pd.DataFrame(rows)


@st.cache_data(ttl=30)
def load_watchlist():
    if os.path.exists(WATCHLIST_FILE):
        return pd.read_csv(WATCHLIST_FILE)
    return pd.DataFrame()


def _colour(val, low, high):
    if val >= high:  return 'green'
    if val >= low:   return 'orange'
    return 'red'


# ═══════════════════════════════════════════════════════
#  PAGE HEADER
# ═══════════════════════════════════════════════════════

st.title('📊 Paper Trading Dashboard')
st.caption(f"Virtual Capital ₹{CAPITAL:,}  ·  Last refresh {datetime.now().strftime('%d %b %Y  %H:%M')}")

closed_df = load_closed()
open_df   = load_open()
wl_df     = load_watchlist()

if closed_df.empty:
    st.info("🕐 No closed trades yet. Run `python paper_trade.py` daily to start tracking.")
    # Still show watchlist if available
    if not wl_df.empty:
        st.subheader('🗂️ Watchlist — Daily Score Comparison')
        wl_df['Date'] = pd.to_datetime(wl_df['Date'])

        # ── Pivot: stocks × dates ──────────────────────────
        pivot = wl_df.pivot_table(
            index='Stock', columns='Date', values='Setup_Score'
        ).sort_index()

        # Keep last 10 trading days only
        pivot = pivot[sorted(pivot.columns)[-10:]]

        # ── Scores: NaN → '─', float → clean int str ─────
        pivot = pivot.fillna('─')
        for c in pivot.columns:
            pivot[c] = pivot[c].apply(
                lambda v: str(int(v)) if isinstance(v, float) and not pd.isna(v) else '─'
            )
        pivot = pivot.astype(str)
        pivot = pivot.replace('nan', '─')

        # Rename columns to short date labels  Jun-07, Jun-08 …
        pivot.columns = [pd.Timestamp(c).strftime('%b-%d')
                         for c in pivot.columns]

        # ── Δ Score: parse numeric safely ─────────────────
        def _to_int(v):
            try: return int(float(v))
            except: return None

        if len(pivot.columns) >= 2:
            def _delta(row):
                a = _to_int(row.iloc[-2])
                b = _to_int(row.iloc[-1])
                if a is None or b is None: return '─'
                d = b - a
                return f'+{d} ↑' if d > 0 else (f'{d} ↓' if d < 0 else '0 ─')
            pivot['Δ'] = pivot.apply(_delta, axis=1)
        else:
            pivot['Δ'] = '─'

        # ── Trend sparkline: 📈 📉 ─ ─────────────────────
        def trend(row):
            vals = [_to_int(v) for v in row if _to_int(v) is not None]
            if len(vals) < 2:
                return '─'
            up   = sum(1 for a, b in zip(vals, vals[1:]) if b > a)
            down = sum(1 for a, b in zip(vals, vals[1:]) if b < a)
            if up > down:   return '↑ up'
            elif down > up: return '↓ dn'
            else:           return '─'

        pivot['Trend'] = pivot.apply(trend, axis=1)

        # Today's extra info from latest scan
        latest_date = wl_df['Date'].max()
        today_wl    = wl_df[wl_df['Date'] == latest_date].set_index('Stock')

        pivot['EMA200']  = today_wl['EMA200']
        pivot['BB Dist'] = today_wl['BB_Dist%'].apply(
            lambda x: f'+{x:.1f}%' if pd.notna(x) else '─')
        pivot['Signal']  = today_wl['Signal']

        # ── Score Breakdown (today only) — human-readable Reason ────
        _bd_cols = ('pts_ema', 'pts_bb', 'pts_vol')
        if all(c in today_wl.columns for c in _bd_cols):
            def _bd(row):
                s = row.name
                if s not in today_wl.index: return '─'
                r = today_wl.loc[s]
                try:
                    e, b, v = int(r['pts_ema']), int(r['pts_bb']), int(r['pts_vol'])
                    ge = '🟢' if e > 0 else '🔴'
                    gb = '🟢' if b > 0 else '🔴'
                    gv = '🟢' if v > 0 else '🔴'
                    return f"{ge}E  {gb}B  {gv}V"
                except Exception:
                    return '─'
            pivot['Reason'] = pivot.apply(_bd, axis=1)
            score_cols = [c for c in pivot.columns
                          if c not in ('Δ','Trend','EMA200','BB Dist','Signal','Reason')]
        else:
            score_cols = [c for c in pivot.columns
                          if c not in ('Δ', 'Trend', 'EMA200', 'BB Dist', 'Signal')]

        def colour_score(val):
            try:
                v = float(val)
                if v >= 8: return 'background-color:#1a3a1a; color:#30d158'
                if v >= 5: return 'background-color:#3a2e00; color:#ff9f0a'
                return            'background-color:#2a1a1a; color:#ff453a'
            except (ValueError, TypeError):
                return ''  # '─' → no colour

        # ── Legend ───────────────────────────────────────────
        st.caption("**🟢** Pass  **🔴** Fail  ·  **E** = EMA200  **B** = Bollinger Band  **V** = Volume")

        styled = (
            pivot.reset_index()
                 .style
                 .map(colour_score, subset=score_cols)
                 .set_properties(**{'text-align': 'center'})
        )

        st.dataframe(styled, width="stretch", hide_index=True)

        # ── Score history line chart ────────────────────────
        if len(pivot.columns) > 3:
            chart_data = wl_df.pivot_table(
                index='Date', columns='Stock', values='Setup_Score'
            )
            st.caption('Score trends over time:')
            st.line_chart(chart_data, height=180)

    # ── Open Positions live journal (before first closed trade too) ──
    enriched_df = load_open_enriched()
    if not enriched_df.empty:
        st.subheader(f'🔓 Open Positions ({len(enriched_df)})')
        for _, pos in enriched_df.iterrows():
            stock   = str(pos['stock']).replace('.NS', '')
            entry   = float(pos['entry'])
            sl      = float(pos['sl'])
            tp      = float(pos['target'])
            cmp     = pos.get('cmp')
            pnl_pct = pos.get('pnl_pct')
            r       = pos.get('r')
            days    = int(pos.get('days', 0))
            dtp     = pos.get('dist_tp_pct')
            dsl     = pos.get('dist_sl_pct')

            pnl_str  = f"{pnl_pct:+.2f}%" if pnl_pct is not None else "—"
            r_str    = f"{r:+.2f}R"       if r       is not None else "—"
            cmp_str  = f"₹{cmp:,.2f}"     if cmp     is not None else "—"
            dtp_str  = f"{dtp:.1f}%"       if dtp     is not None else "—"
            dsl_str  = f"{dsl:.1f}%"       if dsl     is not None else "—"
            border   = '#30d158' if (pnl_pct or 0) >= 0 else '#ff453a'
            val_col  = '#30d158' if (pnl_pct or 0) >= 0 else '#ff453a'

            # TP progress bar
            tp_prog   = pos.get('tp_progress')
            target_r  = pos.get('target_r')
            bar_pct   = max(0, min(100, tp_prog)) if tp_prog is not None else 0
            bar_col   = '#30d158' if bar_pct > 0 else '#8e8e93'
            r_label   = (f"{r:+.2f}R / {target_r:.1f}R"
                         if r is not None and target_r is not None else "—")
            prog_str  = f"{bar_pct:.0f}% toward TP" if tp_prog is not None else "—"

            st.markdown(f"""
<div style="background:#1c1c1e;border-radius:10px;padding:14px 16px;
            border-left:3px solid {border};margin-bottom:10px;max-width:480px">
  <div style="font-size:15px;font-weight:700;color:#0a84ff;margin-bottom:10px">
    {stock}
    <span style="float:right;font-size:11px;background:rgba(48,209,88,.15);
                 color:#30d158;border:1px solid #30d158;border-radius:12px;
                 padding:2px 8px">OPEN &#x2705;</span>
  </div>
  <table style="width:100%;font-size:13px;border-collapse:collapse">
    <tr><td style="color:#8e8e93;padding:3px 0">Entry</td>
        <td style="text-align:right;font-weight:600">&#x20B9;{entry:,.2f}</td>
        <td style="color:#8e8e93;padding:3px 0 3px 20px">CMP</td>
        <td style="text-align:right;font-weight:600;color:{val_col}">{cmp_str}</td></tr>
    <tr><td style="color:#8e8e93;padding:3px 0">PnL</td>
        <td style="text-align:right;font-weight:700;color:{val_col}">{pnl_str}</td>
        <td style="color:#8e8e93;padding:3px 0 3px 20px">R</td>
        <td style="text-align:right;font-weight:700;color:{val_col}">{r_str}</td></tr>
    <tr><td style="color:#8e8e93;padding:3px 0">Days</td>
        <td style="text-align:right;font-weight:600">{days}d</td>
        <td style="color:#8e8e93;padding:3px 0 3px 20px">SL</td>
        <td style="text-align:right;font-weight:600;color:#ff453a">&#x20B9;{sl:,.2f}</td></tr>
    <tr><td style="color:#8e8e93;padding:3px 0">&#x2192; TP</td>
        <td style="text-align:right;font-weight:600;color:#30d158">{dtp_str}</td>
        <td style="color:#8e8e93;padding:3px 0 3px 20px">&#x2193; SL</td>
        <td style="text-align:right;font-weight:600;color:#ff9f0a">{dsl_str}</td></tr>
  </table>
  <div style="margin-top:12px">
    <div style="display:flex;justify-content:space-between;
                font-size:11px;color:#8e8e93;margin-bottom:4px">
      <span>Entry &#x20B9;{entry:,.0f}</span>
      <span style="color:{val_col};font-weight:600">{prog_str} &nbsp;({r_label})</span>
      <span>TP &#x20B9;{tp:,.0f}</span>
    </div>
    <div style="background:#2c2c2e;border-radius:4px;height:6px">
      <div style="background:{bar_col};width:{bar_pct:.1f}%;
                  height:100%;border-radius:4px;transition:width .4s"></div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

    st.stop()

m = compute_metrics(closed_df, CAPITAL)


# ═══════════════════════════════════════════════════════
#  ROW 1: KPI CARDS
# ═══════════════════════════════════════════════════════

c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1:
    st.metric("Total Trades", m['trades'],
              delta=f"{m['wins']}W / {m['losses']}L")
with c2:
    wr_delta = f"{'✅' if m['win_rate']>=55 else '⚠️'}"
    st.metric("Win Rate", f"{m['win_rate']:.1f}%", delta=wr_delta)
with c3:
    pf_delta = f"{'✅' if m['pf']>=2 else '⚠️ vs target 2.0'}"
    st.metric("Profit Factor", m['pf'], delta=pf_delta)
with c4:
    cagr_delta = f"{'✅' if m['cagr']>=8 else '⚠️ target 8%'}"
    st.metric("CAGR", f"{m['cagr']:.1f}%", delta=cagr_delta)
with c5:
    st.metric("Max Drawdown", f"{m['max_dd']:.1f}%")
with c6:
    sh_delta = f"{'✅' if m['sharpe']>=1 else '⚠️'}"
    st.metric("Sharpe", m['sharpe'], delta=sh_delta)


# ═══════════════════════════════════════════════════════
#  ROW 2: Equity Curve + vs Backtest Benchmark
# ═══════════════════════════════════════════════════════

left, right = st.columns([3, 1])

with left:
    st.subheader('📈 Equity Curve')
    eq_vals  = [CAPITAL] + list(CAPITAL + closed_df['pnl'].cumsum())
    eq_dates = ['Start'] + [str(r['date_exit'])[:10]
                            for _, r in closed_df.iterrows()]
    eq_df = pd.DataFrame({'Equity': eq_vals}, index=eq_dates)

    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(eq_vals))),
        y=eq_vals,
        mode='lines+markers',
        name='Paper Equity',
        line=dict(color='#30d158', width=2.5),
        marker=dict(size=5, color='#30d158'),
        fill='tozeroy',
        fillcolor='rgba(48,209,88,0.08)',
        hovertemplate='Trade %{x}<br>₹%{y:,.0f}<extra></extra>'
    ))
    fig.add_hline(y=CAPITAL, line_dash='dot',
                  line_color='#8e8e93',
                  annotation_text=f'Start ₹{CAPITAL:,}',
                  annotation_position='bottom right')
    # Annotate final value
    if len(eq_vals) > 1:
        color_final = '#30d158' if eq_vals[-1] >= CAPITAL else '#ff453a'
        fig.add_annotation(
            x=len(eq_vals)-1, y=eq_vals[-1],
            text=f"₹{eq_vals[-1]:,.0f}",
            showarrow=True, arrowhead=2,
            bgcolor=color_final, font=dict(color='white', size=11),
            borderpad=4
        )
    fig.update_layout(
        height=280, showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(showgrid=False, color='#8e8e93',
                   title='Trade #'),
        yaxis=dict(showgrid=True,
                   gridcolor='rgba(255,255,255,0.06)',
                   tickprefix='₹', tickformat=',.0f',
                   color='#8e8e93')
    )
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader('🎯 vs Backtest')
    bench = {'Win Rate': (67.3, '%'), 'PF': (3.21, ''),
             'Sharpe': (2.16, ''), 'CAGR': (5.0, '%')}
    live  = {'Win Rate': (m['win_rate'], '%'), 'PF': (m['pf'], ''),
             'Sharpe': (m['sharpe'], ''), 'CAGR': (m['cagr'], '%')}

    rows = []
    for metric in bench:
        bv = bench[metric][0]
        lv = live[metric][0]
        unit = bench[metric][1]
        delta = round(lv - bv, 2)
        rows.append({
            'Metric':    metric,
            'Backtest':  f"{bv}{unit}",
            'Live':      f"{lv}{unit}",
            'Δ':         f"{delta:+.2f}{unit}"
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ═══════════════════════════════════════════════════════
#  ROW 3: Monthly Returns + Open Positions
# ═══════════════════════════════════════════════════════

left2, right2 = st.columns([2, 1])

with left2:
    st.subheader('📅 Monthly Returns')
    try:
        df_m = closed_df.copy()
        df_m['month'] = df_m['date_exit'].dt.to_period('M').astype(str)
        monthly = df_m.groupby('month')['pnl'].sum().reset_index()
        monthly['return%'] = (monthly['pnl'] / CAPITAL * 100).round(2)
        monthly['color']   = monthly['return%'].apply(
            lambda x: '#30d158' if x >= 0 else '#ff453a'
        )
        fig2 = go.Figure(go.Bar(
            x=monthly['month'], y=monthly['return%'],
            marker_color=monthly['color'],
            text=[f"{v:+.1f}%" for v in monthly['return%']],
            textposition='outside'
        ))
        fig2.update_layout(
            height=250, showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=0, r=0, t=10, b=0),
            yaxis=dict(showgrid=True,
                       gridcolor='rgba(255,255,255,0.06)',
                       ticksuffix='%', color='#8e8e93'),
            xaxis=dict(color='#8e8e93')
        )
        st.plotly_chart(fig2, width="stretch")
    except Exception as e:
        st.info(f"Monthly chart: more data needed. ({e})")

with right2:
    enriched_df = load_open_enriched()
    st.subheader(f'🔓 Open Positions ({len(enriched_df)})')
    if enriched_df.empty:
        st.info("No open positions.")
    else:
        for _, pos in enriched_df.iterrows():
            stock   = str(pos['stock']).replace('.NS', '')
            entry   = float(pos['entry'])
            sl      = float(pos['sl'])
            tp      = float(pos['target'])
            cmp     = pos.get('cmp')
            pnl_pct = pos.get('pnl_pct')
            r       = pos.get('r')
            days    = int(pos.get('days', 0))
            dtp     = pos.get('dist_tp_pct')
            dsl     = pos.get('dist_sl_pct')

            pnl_str  = f"{pnl_pct:+.2f}%" if pnl_pct is not None else "—"
            r_str    = f"{r:+.2f}R"       if r       is not None else "—"
            cmp_str  = f"₹{cmp:,.2f}"     if cmp     is not None else "—"
            dtp_str  = f"{dtp:.1f}%"      if dtp     is not None else "—"
            dsl_str  = f"{dsl:.1f}%"      if dsl     is not None else "—"
            border   = '#30d158' if (pnl_pct or 0) >= 0 else '#ff453a'
            val_col  = '#30d158' if (pnl_pct or 0) >= 0 else '#ff453a'

            tp_prog  = pos.get('tp_progress')
            target_r = pos.get('target_r')
            bar_pct  = max(0, min(100, tp_prog)) if tp_prog is not None else 0
            bar_col  = '#30d158' if bar_pct > 0 else '#8e8e93'
            r_label  = (f"{r:+.2f}R / {target_r:.1f}R"
                        if r is not None and target_r is not None else "—")
            prog_str = f"{bar_pct:.0f}% toward TP" if tp_prog is not None else "—"

            st.markdown(f"""
<div style="background:#1c1c1e;border-radius:10px;padding:14px 16px;
            border-left:3px solid {border}">
  <div style="font-size:15px;font-weight:700;color:#0a84ff;margin-bottom:10px">
    #{int(pos.get('signal_id', 1)) if 'signal_id' in pos else '—'} {stock}
    <span style="float:right;font-size:11px;background:rgba(48,209,88,.15);
                 color:#30d158;border:1px solid #30d158;border-radius:12px;
                 padding:2px 8px">OPEN ✅</span>
  </div>
  <table style="width:100%;font-size:13px;border-collapse:collapse">
    <tr><td style="color:#8e8e93;padding:2px 0">Entry</td>
        <td style="text-align:right;font-weight:600">₹{entry:,.2f}</td>
        <td style="color:#8e8e93;padding:2px 0 2px 16px">CMP</td>
        <td style="text-align:right;font-weight:600;color:{val_col}">{cmp_str}</td></tr>
    <tr><td style="color:#8e8e93;padding:2px 0">PnL</td>
        <td style="text-align:right;font-weight:700;color:{val_col}">{pnl_str}</td>
        <td style="color:#8e8e93;padding:2px 0 2px 16px">R</td>
        <td style="text-align:right;font-weight:700;color:{val_col}">{r_str}</td></tr>
    <tr><td style="color:#8e8e93;padding:2px 0">Days</td>
        <td style="text-align:right;font-weight:600">{days}d</td>
        <td style="color:#8e8e93;padding:2px 0 2px 16px">SL</td>
        <td style="text-align:right;font-weight:600;color:#ff453a">₹{sl:,.2f}</td></tr>
    <tr><td style="color:#8e8e93;padding:2px 0">→TP</td>
        <td style="text-align:right;font-weight:600;color:#30d158">{dtp_str}</td>
        <td style="color:#8e8e93;padding:2px 0 2px 16px">↓SL</td>
        <td style="text-align:right;font-weight:600;color:#ff9f0a">{dsl_str}</td></tr>
  </table>
  <div style="margin-top:12px">
    <div style="display:flex;justify-content:space-between;
                font-size:11px;color:#8e8e93;margin-bottom:4px">
      <span>Entry ₹{entry:,.0f}</span>
      <span style="color:{val_col};font-weight:600">{prog_str} &nbsp;({r_label})</span>
      <span>TP ₹{tp:,.0f}</span>
    </div>
    <div style="background:#2c2c2e;border-radius:4px;height:6px">
      <div style="background:{bar_col};width:{bar_pct:.1f}%;
                  height:100%;border-radius:4px"></div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
#  ROW 4: Watchlist + Trade Log tabs
# ═══════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5 = st.tabs(['🗂️ Watchlist', '📋 Closed Trades', '📊 Per-Stock', '📈 Charts', '🧠 Analytics'])

with tab1:
    if wl_df.empty:
        st.info("Run `python paper_trade.py` to generate watchlist.")
    else:
        wl_df['Date'] = pd.to_datetime(wl_df['Date'])

        # ── Pivot table: Stock × Date ──────────────────────
        pivot = wl_df.pivot_table(
            index='Stock', columns='Date', values='Setup_Score'
        ).sort_index()
        pivot = pivot[sorted(pivot.columns)[-10:]]   # last 10 days

        # ── Scores → str (fixes PyArrow mixed-type ArrowInvalid error)
        # Convert 6.0 → "6" (not "6.0")
        pivot = pivot.fillna('─')
        for c in pivot.columns:
            pivot[c] = pivot[c].apply(
                lambda v: str(int(v)) if isinstance(v, float) and not pd.isna(v) else '─'
            )
        pivot = pivot.astype(str)
        pivot = pivot.replace('nan', '─')
        pivot.columns = [pd.Timestamp(c).strftime('%b-%d') for c in pivot.columns]

        # ── Δ last two days (parse str safely) ────────────────────────
        def _n(v):
            try: return int(float(v))
            except: return None

        if len(pivot.columns) >= 2:
            def _delta2(row):
                a, b = _n(row.iloc[-2]), _n(row.iloc[-1])
                if a is None or b is None: return '─'
                d = b - a
                return f'+{d} ↑' if d > 0 else (f'{d} ↓' if d < 0 else '0 ─')
            pivot['Δ'] = pivot.apply(_delta2, axis=1)
        else:
            pivot['Δ'] = '─'

        # Trend
        def _trend(row):
            vals = [_n(v) for v in row if _n(v) is not None]
            if len(vals) < 2: return '─'
            up   = sum(1 for a,b in zip(vals, vals[1:]) if b > a)
            down = sum(1 for a,b in zip(vals, vals[1:]) if b < a)
            return '↑ up' if up > down else ('↓ dn' if down > up else '─')

        pivot['Trend'] = pivot.apply(_trend, axis=1)

        # Today's context columns
        latest = wl_df[wl_df['Date'] == wl_df['Date'].max()].set_index('Stock')
        pivot['EMA200']  = latest.get('EMA200', '─')
        pivot['BB Dist'] = latest['BB_Dist%'].apply(
            lambda x: f'+{x:.1f}%' if pd.notna(x) else '─') \
            if 'BB_Dist%' in latest.columns else '─'
        pivot['Signal']  = latest.get('Signal', '─')

        # Score breakdown column (today only) — human-readable: "EMA + BB + Vol"
        has_breakdown = all(c in latest.columns for c in ('pts_ema','pts_bb','pts_vol'))
        if has_breakdown:
            def _breakdown(row):
                stock = row.name
                if stock not in latest.index:
                    return '─'
                r    = latest.loc[stock]
                ema  = int(r.get('pts_ema', 0))
                bb   = int(r.get('pts_bb',  0))
                vol  = int(r.get('pts_vol', 0))
                parts = []
                ge = '🟢' if ema > 0 else '🔴'
                gb = '🟢' if bb  > 0 else '🔴'
                gv = '🟢' if vol > 0 else '🔴'
                return f"{ge}E  {gb}B  {gv}V"
            pivot['Reason'] = pivot.apply(_breakdown, axis=1)
            score_cols_excl = ('Δ', 'Trend', 'EMA200', 'BB Dist', 'Signal', 'Reason')

        # Colour heat-map on score columns
        score_cols = [c for c in pivot.columns
                      if c not in (score_cols_excl if has_breakdown
                                   else ('Δ', 'Trend', 'EMA200', 'BB Dist', 'Signal'))]

        def _col(v):
            try:
                n = float(v)
                if n >= 8: return 'background-color:#1a3a1a;color:#30d158'
                if n >= 5: return 'background-color:#3a2e00;color:#ff9f0a'
                return            'background-color:#2a1a1a;color:#ff453a'
            except (ValueError, TypeError):
                return ''

        # ── Legend ───────────────────────────────────────────
        st.caption("**🟢** Pass  **🔴** Fail  ·  **E** = EMA200  **B** = Bollinger Band  **V** = Volume")

        st.dataframe(
            pivot.reset_index().style
                 .map(_col, subset=score_cols)
                 .set_properties(**{'text-align': 'center'}),
            width="stretch", hide_index=True
        )

        # Line chart history
        if len(sorted(wl_df['Date'].unique())) > 2:
            st.caption('Score history:')
            chart = wl_df.pivot_table(
                index='Date', columns='Stock', values='Setup_Score')
            st.line_chart(chart, height=180)

with tab2:
    if closed_df.empty:
        st.info("No closed trades yet.")
    else:
        show = closed_df.copy()
        show['date_exit']  = show['date_exit'].dt.strftime('%d %b %Y')
        show['date_entry'] = show['date_entry'].dt.strftime('%d %b %Y')
        show['Stock']      = show['stock'].str.replace('.NS', '', regex=False)
        show['P&L ₹']      = show['pnl'].apply(lambda x: f"₹{x:+,.0f}")
        show['%']          = show['pct'].apply(lambda x: f"{x:+.1f}%")
        show['Result']     = show['win'].map({True: '✅', False: '❌'})
        # R Multiple: pnl / risk_amt  (1R = initial risk per trade)
        if 'risk_amt' in show.columns:
            show['R'] = show.apply(
                lambda r: f"{r['pnl'] / r['risk_amt']:+.2f}R"
                if pd.notna(r.get('risk_amt')) and r.get('risk_amt', 0) > 0
                else '─', axis=1)
        else:
            show['R'] = '─'
        display_cols = ['date_exit', 'Stock', 'entry', 'exit_price',
                        'P&L ₹', '%', 'R', 'reason', 'Result']
        def _r_color(val):
            try:
                v = float(str(val).replace('R',''))
                if v >= 1.5:  return 'color:#30d158'
                if v >= 0:    return 'color:#ff9f0a'
                return               'color:#ff453a'
            except: return ''
        st.dataframe(
            show[display_cols]
                .sort_values('date_exit', ascending=False)
                .style.map(_r_color, subset=['R'])
                .set_properties(**{'text-align': 'center'}),
            width="stretch", hide_index=True
        )

with tab3:
    if closed_df.empty:
        st.info("No data yet.")
    else:
        # Backtest PF baseline for comparison
        _BT_PF = {
            'TITAN':3.78,'M&M':3.03,'NTPC':2.75,'WIPRO':2.67,'TECHM':2.54,
            'BPCL':2.50,'TCS':2.49,'SUNPHARMA':2.29,'POWERGRID':2.28,'INFY':2.27,
            'APOLLOHOSP':2.22,'HCLTECH':2.03,'BAJAJ-AUTO':1.98,'ASIANPAINT':1.82,
            'ADANIPORTS':1.78,'AXISBANK':1.77,'RELIANCE':1.67,'SBIN':1.64,
            'ICICIBANK':1.63,'LT':1.47,'HINDUNILVR':1.39,'KOTAKBANK':1.28,
            'HDFCBANK':1.26,'MARUTI':1.13,'TMPV':0.91,
        }
        per_stock = []
        _df = closed_df.copy()
        _df['date_entry'] = pd.to_datetime(_df['date_entry'], errors='coerce')
        _df['date_exit']  = pd.to_datetime(_df['date_exit'],  errors='coerce')
        for stk, grp in _df.groupby('stock'):
            name = stk.replace('.NS', '')
            t    = len(grp); w = grp['win'].sum()
            gp   = grp[grp['pnl'] > 0]['pnl'].sum()
            gl   = abs(grp[grp['pnl'] < 0]['pnl'].sum())
            pf   = round(gp / gl if gl > 0 else 999, 2)
            hold = grp.apply(
                lambda r: (r['date_exit'] - r['date_entry']).days
                if pd.notna(r['date_exit']) and pd.notna(r['date_entry']) else None, axis=1
            ).dropna()
            avg_hold  = round(hold.mean(), 1) if len(hold) > 0 else '─'
            bt_pf_val = _BT_PF.get(name, '─')
            per_stock.append({
                'Stock':    name,
                'Trades':   t,
                'Win%':     round(w / t * 100, 1),
                'Live PF':  pf,
                'BT PF':    bt_pf_val,
                'Avg Hold': f"{avg_hold}d" if avg_hold != '─' else '─',
                'Net P&L':  f"₹{gp - gl:+,.0f}",
            })

        ps_df = pd.DataFrame(per_stock).sort_values('Live PF', ascending=False)

        def _pf_color(val):
            try:
                v = float(val)
                if v >= 1.8: return 'color:#30d158'
                if v >= 1.3: return 'color:#ff9f0a'
                return               'color:#ff453a'
            except: return ''

        st.dataframe(
            ps_df.style
                .map(_pf_color, subset=['Live PF', 'BT PF'])
                .set_properties(**{'text-align': 'center'}),
            width="stretch", hide_index=True
        )
        st.caption("BT PF = Backtest in-sample (2015–2024). Compare after 10+ live trades per stock.")

    # ── Trade Outcome Matrix ──────────────────────────────
    st.subheader('🎯 Trade Outcome Matrix')
    if closed_df.empty and load_open().empty:
        st.info("No trade data yet.")
    else:
        _om_closed = closed_df.copy()
        _om_open   = load_open().copy()

        matrix = {}
        # Closed trades
        if not _om_closed.empty:
            for _, row in _om_closed.iterrows():
                stk = row['stock'].replace('.NS', '')
                if stk not in matrix:
                    matrix[stk] = {'Trades': 0, 'Open': 0, 'TP': 0, 'SL': 0, 'Other': 0}
                matrix[stk]['Trades'] += 1
                reason = str(row.get('reason', '')).upper()
                if 'TARGET' in reason or 'TAKE_PROFIT' in reason:
                    matrix[stk]['TP'] += 1
                elif 'STOP' in reason:
                    matrix[stk]['SL'] += 1
                else:
                    matrix[stk]['Other'] += 1
        # Open positions
        if not _om_open.empty:
            for _, row in _om_open.iterrows():
                stk = row['stock'].replace('.NS', '')
                if stk not in matrix:
                    matrix[stk] = {'Trades': 0, 'Open': 0, 'TP': 0, 'SL': 0, 'Other': 0}
                matrix[stk]['Open']   += 1
                matrix[stk]['Trades'] += 1

        rows_om = []
        for stk, d in sorted(matrix.items()):
            closed_count = d['TP'] + d['SL'] + d['Other']
            win_pct = round(d['TP'] / closed_count * 100, 0) if closed_count > 0 else '─'
            rows_om.append({
                'Stock':  stk,
                'Trades': d['Trades'],
                'Open':   d['Open']   if d['Open']   > 0 else '─',
                'TP ✅':  d['TP']    if d['TP']    > 0 else '─',
                'SL ❌':  d['SL']    if d['SL']    > 0 else '─',
                'Win%':   f"{int(win_pct)}%" if win_pct != '─' else '─',
            })

        om_df = pd.DataFrame(rows_om).sort_values('Trades', ascending=False)

        def _win_color(val):
            try:
                v = float(str(val).replace('%', ''))
                if v >= 60: return 'color:#30d158'
                if v >= 40: return 'color:#ff9f0a'
                return               'color:#ff453a'
            except: return ''

        st.dataframe(
            om_df.style
                .map(_win_color, subset=['Win%'])
                .set_properties(**{'text-align': 'center'}),
            width='stretch', hide_index=True
        )


with tab4:
    from config import TICKERS
    stock_options = [t.replace('.NS', '') for t in TICKERS]
    col_sel, col_period = st.columns([2, 1])
    with col_sel:
        selected_stock = st.selectbox('Stock', stock_options, index=0)
    with col_period:
        period = st.selectbox('Period', ['3mo', '6mo', '1y', '2y'], index=1)

    import yfinance as yf
    from plotly.subplots import make_subplots
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from paper_trade import _drop_partial_candle

    @st.cache_data(ttl=300)
    def fetch_chart_data(ticker, per):
        df = yf.download(ticker + '.NS', period=per,
                         progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = _drop_partial_candle(df)
        sma = df['Close'].rolling(20).mean()
        std = df['Close'].rolling(20).std()
        df['BB_upper'] = sma + 2 * std
        df['BB_lower'] = sma - 2 * std
        df['BB_mid']   = sma
        df['EMA200']   = df['Close'].ewm(span=200, adjust=False).mean()
        df['EMA50']    = df['Close'].ewm(span=50,  adjust=False).mean()
        delta = df['Close'].diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        df['RSI'] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
        return df

    with st.spinner(f'Loading {selected_stock}...'):
        df_c = fetch_chart_data(selected_stock, period)

    if df_c.empty:
        st.warning("Data not available.")
    else:
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            row_heights=[0.65, 0.15, 0.20],
            vertical_spacing=0.03
        )

        # Candlestick
        fig.add_trace(go.Candlestick(
            x=df_c.index,
            open=df_c['Open'], high=df_c['High'],
            low=df_c['Low'],   close=df_c['Close'],
            name='Price',
            increasing_line_color='#26a69a', decreasing_line_color='#ef5350',
            increasing_fillcolor='#26a69a',  decreasing_fillcolor='#ef5350',
        ), row=1, col=1)

        # Bollinger Bands
        fig.add_trace(go.Scatter(x=df_c.index, y=df_c['BB_upper'],
            line=dict(color='rgba(100,210,255,0.5)', width=1, dash='dot'),
            name='BB', showlegend=True), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_c.index, y=df_c['BB_lower'],
            line=dict(color='rgba(100,210,255,0.5)', width=1, dash='dot'),
            fill='tonexty', fillcolor='rgba(100,210,255,0.05)',
            showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_c.index, y=df_c['BB_mid'],
            line=dict(color='rgba(100,210,255,0.25)', width=1),
            showlegend=False), row=1, col=1)

        # EMA200
        fig.add_trace(go.Scatter(x=df_c.index, y=df_c['EMA200'],
            line=dict(color='#ef5350', width=1.5, dash='dash'),
            name='EMA200'), row=1, col=1)

        # EMA50
        fig.add_trace(go.Scatter(x=df_c.index, y=df_c['EMA50'],
            line=dict(color='#FFD700', width=1.2),
            name='EMA50'), row=1, col=1)

        # BUY Signal markers
        signals = df_c[
            (df_c['Close'].shift(1) <= df_c['BB_lower'].shift(1)) &
            (df_c['Close'] > df_c['BB_lower']) &
            (df_c['Close'] > df_c['EMA200'])
        ]
        if not signals.empty:
            fig.add_trace(go.Scatter(
                x=signals.index, y=signals['Low'] * 0.995,
                mode='markers',
                marker=dict(symbol='triangle-up', size=12,
                            color='#00FF88',
                            line=dict(color='white', width=1)),
                name='BUY Signal'
            ), row=1, col=1)

        # Volume
        vol_colors = ['#26a69a' if c >= o else '#ef5350'
                      for c, o in zip(df_c['Close'], df_c['Open'])]
        fig.add_trace(go.Bar(
            x=df_c.index, y=df_c['Volume'],
            marker_color=vol_colors, marker_opacity=0.6,
            name='Volume', showlegend=False
        ), row=2, col=1)

        # RSI
        fig.add_trace(go.Scatter(
            x=df_c.index, y=df_c['RSI'],
            line=dict(color='#00E5FF', width=1.5),
            name='RSI', showlegend=False
        ), row=3, col=1)
        fig.add_hline(y=70, line_dash='dash',
                      line_color='rgba(239,83,80,0.5)', row=3, col=1)
        fig.add_hline(y=30, line_dash='dash',
                      line_color='rgba(38,166,154,0.5)', row=3, col=1)
        fig.add_hline(y=50, line_dash='dot',
                      line_color='rgba(255,255,255,0.15)', row=3, col=1)

        # Dark theme — matching the photo
        fig.update_layout(
            height=640,
            paper_bgcolor='#0d1117',
            plot_bgcolor='#0d1117',
            font=dict(color='#c9d1d9', size=11),
            margin=dict(l=60, r=60, t=44, b=20),
            legend=dict(
                orientation='h', x=0, y=1.04,
                bgcolor='rgba(0,0,0,0)',
                font=dict(size=10, color='#c9d1d9')
            ),
            xaxis_rangeslider_visible=False,
            title=dict(
                text=f'  {selected_stock}  ·  BB Bands + EMA200/50 + RSI',
                font=dict(size=13, color='#58a6ff'), x=0
            )
        )
        for i in range(1, 4):
            fig.update_xaxes(
                row=i, col=1,
                gridcolor='rgba(255,255,255,0.05)',
                zerolinecolor='rgba(255,255,255,0.08)',
                showgrid=True, color='#8b949e'
            )
        fig.update_yaxes(row=1, col=1,
            gridcolor='rgba(255,255,255,0.05)',
            tickprefix='₹', tickformat=',.0f',
            side='right', color='#8b949e')
        fig.update_yaxes(row=2, col=1,
            gridcolor='rgba(255,255,255,0.04)',
            title_text='Vol', title_font=dict(size=9),
            side='right', color='#8b949e')
        fig.update_yaxes(row=3, col=1,
            range=[0, 100], gridcolor='rgba(255,255,255,0.04)',
            title_text='RSI', title_font=dict(size=9),
            tickvals=[30, 50, 70], side='right', color='#8b949e')

        st.plotly_chart(fig, width='stretch')

        if not signals.empty:
            st.success(f"🟢 {len(signals)} BUY signal(s) visible — "
                       f"green ▲ triangles on chart")
        else:
            st.info("No BUY signals in selected period.")


with tab5:
    # ── Load recommendations ─────────────────────────────
    from config import REC_FILE, STRATEGY_STATS_FILE as SSTATS
    from outcome_engine import query_strategy

    rec_df = pd.read_csv(REC_FILE) if os.path.exists(REC_FILE) else pd.DataFrame()

    # ── KPIs ─────────────────────────────────────────────
    st.subheader('📋 Recommendation Analytics')

    if rec_df.empty:
        st.info('No signals yet. Run `python paper_trade.py` daily.')
    else:
        rec_df['pnl'] = pd.to_numeric(rec_df.get('pnl', pd.Series()), errors='coerce').fillna(0)
        closed_r = rec_df[rec_df['status'] != 'OPEN']
        open_r   = rec_df[rec_df['status'] == 'OPEN']

        # ── Signal counter cards ─────────────────────────
        k1, k2, k3, k4 = st.columns(4)
        k1.metric('Total Signals',  len(rec_df))
        k2.metric('Open',           len(open_r))
        k3.metric('Closed',         len(closed_r))
        k4.metric('Win Rate',
                  f"{round(closed_r['pnl'].gt(0).mean()*100,1)}%" if len(closed_r) > 0 else '─')

        # ── Open Signals table ───────────────────────────
        st.markdown('#### 🔓 Open Signals')
        if open_r.empty:
            st.info('No open signals.')
        else:
            show_open = open_r.copy()
            show_open['signal_date'] = pd.to_datetime(show_open['signal_date']).dt.strftime('%d %b')
            days_open = (pd.Timestamp.now() - pd.to_datetime(open_r['signal_date'])).dt.days
            show_open['days_open'] = days_open.values
            disp_cols = ['signal_id','signal_date','stock','score','entry','sl','target','rr',
                         'market_regime','days_open']
            disp_cols = [c for c in disp_cols if c in show_open.columns]
            st.dataframe(show_open[disp_cols], width='stretch', hide_index=True)

        # ── Closed Signals table ─────────────────────────
        if not closed_r.empty:
            st.markdown('#### ✅ Closed Signals')
            show_cl = closed_r.copy()
            show_cl['signal_date'] = pd.to_datetime(show_cl['signal_date']).dt.strftime('%d %b')
            show_cl['pnl_fmt'] = show_cl['pnl'].apply(lambda x: f"₹{x:+,.0f}")
            cl_cols = ['signal_id','signal_date','stock','score','entry',
                       'exit_price','pnl_fmt','pct','status','hold_days','market_regime']
            cl_cols = [c for c in cl_cols if c in show_cl.columns]

            def highlight_status(row):
                if row.get('status') == 'TARGET_HIT':
                    return ['background-color:#1a3a1a'] * len(row)
                elif row.get('status') == 'STOP_LOSS':
                    return ['background-color:#2a1a1a'] * len(row)
                return [''] * len(row)

            st.dataframe(
                show_cl[cl_cols].style.apply(highlight_status, axis=1),
                width='stretch', hide_index=True
            )

            # ── PnL bar chart ────────────────────────────
            st.markdown('#### 💰 P&L per Signal')
            pnl_fig = go.Figure(go.Bar(
                x=[f"#{int(r['signal_id'])} {r['stock']}" for _, r in closed_r.iterrows()],
                y=closed_r['pnl'].tolist(),
                marker_color=['#30d158' if p > 0 else '#ff453a'
                              for p in closed_r['pnl']],
                text=[f"₹{p:+,.0f}" for p in closed_r['pnl']],
                textposition='outside'
            ))
            pnl_fig.update_layout(
                height=280, paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=0,r=0,t=10,b=0),
                yaxis=dict(gridcolor='rgba(255,255,255,0.06)',
                           tickprefix='₹', color='#8e8e93'),
                xaxis=dict(color='#8e8e93')
            )
            st.plotly_chart(pnl_fig, width='stretch')

        # ── 5/10/20 day return analysis ──────────────────
        ret_cols = ['return_5d', 'return_10d', 'return_20d']
        if any(c in rec_df.columns for c in ret_cols):
            has_data = {c: pd.to_numeric(rec_df[c], errors='coerce').dropna()
                        for c in ret_cols if c in rec_df.columns}
            has_data = {k: v for k, v in has_data.items() if len(v) > 0}
            if has_data:
                st.markdown('#### 📅 Avg Return by Holding Period')
                r1, r2, r3 = st.columns(3)
                for col, metric_col in zip(ret_cols, [r1, r2, r3]):
                    if col in has_data:
                        avg = round(has_data[col].mean(), 2)
                        label = col.replace('return_','').replace('d',' Day Avg Return')
                        metric_col.metric(label, f"{avg:+.2f}%")

        # ── Market Regime breakdown ──────────────────────
        if 'market_regime' in rec_df.columns and not closed_r.empty:
            st.markdown('#### 🌍 Performance by Market Regime')
            regime_rows = []
            for reg, grp in closed_r.groupby('market_regime'):
                if not reg or reg == 'UNKNOWN':
                    continue
                gp = grp[grp['pnl']>0]['pnl'].sum()
                gl = abs(grp[grp['pnl']<0]['pnl'].sum())
                regime_rows.append({
                    'Regime': reg,
                    'Signals': len(grp),
                    'Win%': f"{round(grp['pnl'].gt(0).mean()*100,1)}%",
                    'PF': round(gp/gl if gl>0 else 999, 2),
                    'Net PnL': f"₹{round(gp-gl):+,}"
                })
            if regime_rows:
                st.dataframe(pd.DataFrame(regime_rows),
                             width='stretch', hide_index=True)

        # ── AI Suggestions ───────────────────────────────
        st.markdown('#### 🤖 AI Suggestions')
        if len(closed_r) >= 3:
            suggestions = []
            for stk, grp in closed_r.groupby('stock'):
                tw = len(grp); ww = grp['pnl'].gt(0).sum()
                sp = grp[grp['pnl']>0]['pnl'].sum()
                sl = abs(grp[grp['pnl']<0]['pnl'].sum())
                pf_s = round(sp/sl if sl>0 else 999, 2)
                wr_s = round(ww/tw*100, 1)
                if pf_s < 1.0:
                    suggestions.append(f"⚠️  **{stk}** — PF {pf_s} over {tw} trades. Consider removing.")
                elif pf_s > 3.0:
                    suggestions.append(f"✅  **{stk}** — PF {pf_s} over {tw} trades. Strong performer.")
                if wr_s < 40:
                    suggestions.append(f"⚠️  **{stk}** — WR {wr_s}% too low. Review entry conditions.")
            if suggestions:
                for s in suggestions:
                    st.markdown(s)
            else:
                st.info('No strong patterns yet. Need 3+ closed trades per stock.')
        else:
            st.info(f'Need 3+ closed trades for AI suggestions. Current: {len(closed_r)}')

    # ════════════════════════════════════════════════════
    #  LEVEL 4 ANALYTICS  (uses closed_df — paper_trades)
    # ════════════════════════════════════════════════════
    st.divider()

    if closed_df.empty:
        st.info('📭 No closed trades yet — analytics unlock after first trade closes.')
    else:
        _an = closed_df.copy()
        _an['date_entry'] = pd.to_datetime(_an['date_entry'], format='mixed', dayfirst=False)
        _an['date_exit']  = pd.to_datetime(_an['date_exit'],  format='mixed', dayfirst=False)
        _an['hold_days']  = (_an['date_exit'] - _an['date_entry']).dt.days.clip(lower=0)
        _an['risk_amt']   = pd.to_numeric(_an.get('risk_amt', 20000), errors='coerce').fillna(20000)
        _an['R']          = _an['pnl'] / _an['risk_amt']

        # ── Expectancy ───────────────────────────────────
        st.subheader('📐 Expectancy')
        _wr   = _an['win'].mean()
        _wins = _an[_an['win'] == True]
        _loss = _an[_an['win'] == False]
        _avgR_w = round(_wins['R'].mean(), 2) if not _wins.empty else 0
        _avgR_l = round(_loss['R'].mean(), 2) if not _loss.empty else 0
        _exp    = round(_wr * _avgR_w + (1 - _wr) * _avgR_l, 3)
        _avg_R  = round(_an['R'].mean(), 2)

        e1, e2, e3, e4 = st.columns(4)
        e1.metric('Avg R / Trade',  f"{_avg_R:+.2f}R")
        e2.metric('Avg Win',        f"+{_avgR_w:.2f}R")
        e3.metric('Avg Loss',       f"{_avgR_l:.2f}R")
        _exp_color = "normal" if _exp > 0 else "inverse"
        e4.metric('Expectancy',     f"{_exp:+.3f}R / trade",
                  delta="Positive ✅" if _exp > 0 else "Negative ❌",
                  delta_color=_exp_color)
        st.caption("Expectancy = (WR × Avg Win R) + (LR × Avg Loss R).  Target: > +0.3R per trade.")

        st.divider()

        # ── Exit Reason Analytics ────────────────────────
        st.subheader('🚪 Exit Reason Analytics')
        _reasons = _an.copy()
        _reasons['reason_clean'] = _reasons['reason'].str.upper().str.strip()
        _reason_rows = []
        for rsn, grp in _reasons.groupby('reason_clean'):
            gp = grp[grp['pnl'] > 0]['pnl'].sum()
            gl = abs(grp[grp['pnl'] < 0]['pnl'].sum())
            _reason_rows.append({
                'Exit Type':  rsn.replace('_', ' ').title(),
                'Count':      len(grp),
                'Win%':       f"{round(grp['win'].mean()*100,1)}%",
                'PF':         round(gp / gl if gl > 0 else 999, 2),
                'Avg R':      f"{round(grp['R'].mean(), 2):+.2f}R",
                'Avg PnL':    f"₹{round(grp['pnl'].mean()):+,}",
            })
        if _reason_rows:
            st.dataframe(pd.DataFrame(_reason_rows), width='stretch', hide_index=True)

        st.divider()

        # ── Holding Period Analytics ─────────────────────
        st.subheader('⏱️ Holding Period Analytics')
        _hp_bins  = [(1, 5, '1–5 days'), (6, 10, '6–10 days'), (11, 20, '11–20 days'), (21, 999, '21+ days')]
        _hp_rows  = []
        for lo, hi, label in _hp_bins:
            grp = _an[(_an['hold_days'] >= lo) & (_an['hold_days'] <= hi)]
            if grp.empty:
                continue
            gp = grp[grp['pnl'] > 0]['pnl'].sum()
            gl = abs(grp[grp['pnl'] < 0]['pnl'].sum())
            _hp_rows.append({
                'Period':    label,
                'Trades':    len(grp),
                'Win%':      f"{round(grp['win'].mean()*100,1)}%",
                'PF':        round(gp / gl if gl > 0 else 999, 2),
                'Avg R':     f"{round(grp['R'].mean(), 2):+.2f}R",
                'Avg Hold':  f"{round(grp['hold_days'].mean(), 1)}d",
            })
        if _hp_rows:
            st.dataframe(pd.DataFrame(_hp_rows), width='stretch', hide_index=True)
            st.caption("Best holding period batti entry/exit timing refine cheyyachu — after 20+ trades.")
        else:
            st.info('Need more closed trades to show holding period breakdown.')

        st.divider()

        # ── Monthly Heatmap ──────────────────────────────
        st.subheader('📅 Monthly P&L Heatmap')
        _an['month'] = _an['date_exit'].dt.to_period('M').astype(str)
        monthly = _an.groupby('month').agg(
            PnL=('pnl', 'sum'),
            Trades=('pnl', 'count'),
            Wins=('win', 'sum')
        ).reset_index()
        monthly['Win%'] = (monthly['Wins'] / monthly['Trades'] * 100).round(1)
        monthly['PnL ₹'] = monthly['PnL'].apply(lambda x: f"₹{x:+,.0f}")

        if len(monthly) >= 1:
            # Bar chart
            m_colors = ['#30d158' if v > 0 else '#ff453a' for v in monthly['PnL']]
            m_fig = go.Figure(go.Bar(
                x=monthly['month'], y=monthly['PnL'],
                marker_color=m_colors,
                text=monthly['PnL ₹'], textposition='outside',
            ))
            m_fig.update_layout(
                height=240, paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=0, r=0, t=10, b=30),
                yaxis=dict(gridcolor='rgba(255,255,255,0.06)',
                           tickprefix='₹', color='#8e8e93'),
                xaxis=dict(color='#8e8e93')
            )
            st.plotly_chart(m_fig, width='stretch')
            # Summary table
            st.dataframe(
                monthly[['month','Trades','Win%','PnL ₹']].rename(columns={'month':'Month'}),
                width='stretch', hide_index=True
            )
        else:
            st.info('Need trades across multiple months for heatmap.')

    # ── Strategy DB ──────────────────────────────────────
    st.divider()
    st.subheader('📊 Strategy Performance')
    st.code(query_strategy(), language=None)

    # ── Strategy Health Panel ─────────────────────────────
    st.divider()
    st.subheader('💚 Strategy Health')

    if not closed_df.empty and len(closed_df) >= 3:
        _pnl    = closed_df['pnl'].values
        _wins   = closed_df['win'].astype(bool)
        _wr     = round(closed_df['win'].mean() * 100, 1)
        _gp     = closed_df[closed_df['pnl'] > 0]['pnl'].sum()
        _gl     = abs(closed_df[closed_df['pnl'] < 0]['pnl'].sum())
        _pf     = round(_gp / _gl if _gl > 0 else 999, 2)

        # Rolling 10-trade stats
        _roll_n = min(10, len(closed_df))
        _last   = closed_df.tail(_roll_n)
        _r_wr   = round(_last['win'].mean() * 100, 1)
        _r_gp   = _last[_last['pnl'] > 0]['pnl'].sum()
        _r_gl   = abs(_last[_last['pnl'] < 0]['pnl'].sum())
        _r_pf   = round(_r_gp / _r_gl if _r_gl > 0 else 999, 2)

        # Max Drawdown on equity curve
        eq      = closed_df['pnl'].cumsum().values
        peak    = 0; max_dd = 0
        for v in eq:
            if v > peak: peak = v
            dd = (peak - v)
            if dd > max_dd: max_dd = dd
        max_dd_pct = round(-max_dd / CAPITAL * 100, 2)

        # Status
        if _r_pf >= 1.5 and _r_wr >= 40:
            status_icon, status_text, status_color = '🟢', 'Healthy', '#30d158'
        elif _r_pf >= 1.0:
            status_icon, status_text, status_color = '🟡', 'Caution', '#ff9f0a'
        else:
            status_icon, status_text, status_color = '🔴', 'Review Strategy', '#ff453a'

        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric('All-Time PF',     _pf)
        h2.metric(f'Rolling WR ({_roll_n})',  f'{_r_wr}%')
        h3.metric(f'Rolling PF ({_roll_n})',  _r_pf)
        h4.metric('Max Drawdown',    f'{max_dd_pct}%')
        h5.markdown(
            f"<div style='padding:12px 0;font-size:22px;text-align:center'>{status_icon}</div>"
            f"<div style='text-align:center;color:{status_color};font-weight:bold'>{status_text}</div>",
            unsafe_allow_html=True
        )
    else:
        st.info(f'Need 3+ closed trades for Strategy Health. Current: {len(closed_df)}')

    # ── Trade Timeline ────────────────────────────────────
    st.divider()
    st.subheader('📈 Trade Timeline')

    if closed_df.empty:
        st.info('No closed trades yet.')
    else:
        _tl = closed_df.copy().reset_index(drop=True)
        _tl['date_exit'] = pd.to_datetime(_tl['date_exit'], errors='coerce')
        _tl = _tl.sort_values('date_exit').reset_index(drop=True)
        _tl['Trade#']    = ['#' + str(i+1) for i in range(len(_tl))]
        _tl['label']     = _tl.apply(
            lambda r: f"#{r.name+1} {r['stock'].replace('.NS','')}  {r['pct']:+.1f}%", axis=1)
        _tl['cumPnL']    = _tl['pnl'].cumsum()
        _tl['colour']    = _tl['pnl'].apply(lambda x: '#30d158' if x > 0 else '#ff453a')

        import plotly.graph_objects as _go_tl
        tl_fig = _go_tl.Figure()

        # Bars
        tl_fig.add_trace(_go_tl.Bar(
            x=_tl['label'], y=_tl['pnl'],
            marker_color=_tl['colour'].tolist(),
            name='Trade P&L',
            text=[f"₹{v:+,.0f}" for v in _tl['pnl']],
            textposition='outside', textfont_size=10,
        ))

        # Cumulative overlay
        tl_fig.add_trace(_go_tl.Scatter(
            x=_tl['label'], y=_tl['cumPnL'],
            mode='lines+markers', name='Cumulative P&L',
            line=dict(color='#0a84ff', width=2),
            yaxis='y2'
        ))

        tl_fig.update_layout(
            height=320,
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=0, r=0, t=10, b=80),
            legend=dict(orientation='h', y=1.1),
            yaxis=dict(title='Trade P&L ₹', gridcolor='rgba(255,255,255,0.06)',
                       tickprefix='₹', color='#8e8e93'),
            yaxis2=dict(title='Cumulative ₹', overlaying='y', side='right',
                        color='#0a84ff', showgrid=False),
            xaxis=dict(color='#8e8e93', tickangle=-35),
            barmode='relative'
        )
        st.plotly_chart(tl_fig, width='stretch')


# ═══════════════════════════════════════════════════════
#  FOOTER
# ═══════════════════════════════════════════════════════

st.divider()
st.caption(
    "📡 Paper Trading System — No real money at risk.  "
    "Run `python paper_trade.py` daily after 3:30 PM IST.  "
    "| Streamlit auto-refreshes every 30s."
)

# Auto-refresh every 30s
st.markdown("""
<script>
  setTimeout(() => window.location.reload(), 30000);
</script>
""", unsafe_allow_html=True)
