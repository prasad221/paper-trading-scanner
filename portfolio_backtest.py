"""
Professional Portfolio Backtest
- 10 year data, Nifty 50
- Portfolio metrics (not just per-stock)
- Walk-forward test
- Enhanced Bollinger + EMA200
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
from backtester import backtest

NIFTY50 = [
    'RELIANCE.NS','TCS.NS','HDFCBANK.NS','INFY.NS','ICICIBANK.NS',
    'HINDUNILVR.NS','ITC.NS','SBIN.NS','BHARTIARTL.NS','KOTAKBANK.NS',
    'LT.NS','AXISBANK.NS','ASIANPAINT.NS','MARUTI.NS','TITAN.NS',
    'BAJFINANCE.NS','WIPRO.NS','HCLTECH.NS','SUNPHARMA.NS','ULTRACEMCO.NS',
    'BAJAJFINSV.NS','NTPC.NS','COALINDIA.NS','TECHM.NS','JSWSTEEL.NS',
    'TATASTEEL.NS','GRASIM.NS','HINDALCO.NS','ONGC.NS','BPCL.NS',
    'DIVISLAB.NS','CIPLA.NS','DRREDDY.NS','EICHERMOT.NS','HEROMOTOCO.NS',
    'ADANIPORTS.NS','SBILIFE.NS','BRITANNIA.NS','APOLLOHOSP.NS',
    'INDUSINDBK.NS','SHREECEM.NS','TATACONSUM.NS','HDFCLIFE.NS',
    'POWERGRID.NS','NESTLEIND.NS','TATAMOTOR.NS','M&M.NS','BAJAJ-AUTO.NS',
    'UPL.NS','ADANIENT.NS'
]

def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def bollinger_ema200(df, period=20, std_dev=2):
    """Enhanced: Bollinger + EMA200 uptrend filter"""
    df = df.copy()
    sma = df['Close'].rolling(period).mean()
    std = df['Close'].rolling(period).std()
    df['bb_upper'] = sma + std_dev * std
    df['bb_lower'] = sma - std_dev * std
    df['ema200']   = ema(df['Close'], 200)
    df['buy'] = (
        (df['Close'].shift(1) <= df['bb_lower'].shift(1)) &
        (df['Close'] > df['bb_lower']) &
        (df['Close'] > df['ema200'])
    )
    df['sell'] = df['Close'] >= df['bb_upper']
    return df

def portfolio_metrics(all_trades, initial_capital=5000000, years=10):
    """Aggregate all trades into portfolio-level metrics"""
    if all_trades.empty:
        return {}
    total    = len(all_trades)
    wins     = all_trades['win'].sum()
    losses   = total - wins
    win_rate = wins / total * 100
    gross_profit = all_trades[all_trades['pnl'] > 0]['pnl'].sum()
    gross_loss   = abs(all_trades[all_trades['pnl'] < 0]['pnl'].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    total_pnl    = all_trades['pnl'].sum()
    cagr = ((1 + total_pnl/initial_capital) ** (1/years) - 1) * 100
    avg_win  = all_trades[all_trades['pnl']>0]['pnl_pct'].mean()
    avg_loss = all_trades[all_trades['pnl']<0]['pnl_pct'].mean()
    return {
        'Total Trades'  : total,
        'Winners'       : int(wins),
        'Losers'        : int(losses),
        'Win Rate %'    : round(win_rate, 1),
        'Profit Factor' : round(pf, 2),
        'Total PnL'     : round(total_pnl, 0),
        'CAGR %'        : round(cagr, 1),
        'Avg Win %'     : round(avg_win, 2),
        'Avg Loss %'    : round(avg_loss, 2),
    }

def run_period(tickers, start, end, label):
    """Run backtest for a given date range"""
    all_trades = []
    stock_results = []
    
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start, end=end,
                           progress=False, auto_adjust=True)
            if df.empty or len(df) < 250: continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df2 = bollinger_ema200(df)
            trades, metrics, _ = backtest(df2)
            if not trades.empty:
                trades['stock'] = ticker.replace('.NS','')
                all_trades.append(trades)
                stock_results.append({
                    'Stock'   : ticker.replace('.NS',''),
                    'Trades'  : metrics['total_trades'],
                    'WinRate%': metrics['win_rate'],
                    'PF'      : round(metrics['profit_factor'], 2),
                    'Return%' : metrics['total_return'],
                    'MaxDD%'  : metrics['max_drawdown'],
                })
        except Exception as e:
            pass
    
    all_df = pd.concat(all_trades) if all_trades else pd.DataFrame()
    port   = portfolio_metrics(all_df)
    
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"  Period: {start} → {end}")
    print(f"{'='*55}")
    
    if port:
        targets = {
            'Total Trades'  : ('>100', lambda v: v > 100),
            'Win Rate %'    : ('>50%', lambda v: v > 50),
            'Profit Factor' : ('>1.5', lambda v: v > 1.5),
        }
        for k, v in port.items():
            tgt = targets.get(k)
            icon = ''
            if tgt:
                icon = ' ✅' if tgt[1](v) else f' ❌ (need {tgt[0]})'
            print(f"  {k:<20}: {v}{icon}")
    
    sr = pd.DataFrame(stock_results)
    if not sr.empty:
        per_stock = sr['Trades'].mean()
        print(f"\n  Avg trades/stock  : {per_stock:.1f} {'✅' if per_stock >= 20 else '❌ need ≥ 20'}")
        print(f"  Stocks with ≥10 T : {len(sr[sr['Trades']>=10])}/{len(sr)}")
        print(f"\n  Top 5 stocks:")
        valid = sr[sr['PF'].between(0.01, 50)]
        print(valid.sort_values('PF', ascending=False).head(5)[
            ['Stock','Trades','WinRate%','PF','Return%']
        ].to_string(index=False))
    
    return all_df, sr

if __name__ == '__main__':
    print("\n🚀 Professional Portfolio Backtest — Bollinger + EMA200")
    print("   Nifty 50 | 10-year in-sample | 2-year walk-forward")

    # --- FULL 10-YEAR BACKTEST ---
    all_df_full, sr_full = run_period(
        NIFTY50, '2015-01-01', '2024-12-31',
        '📊 IN-SAMPLE: 10 years (2015-2024)'
    )

    # --- WALK-FORWARD TEST ---
    _, sr_wf = run_period(
        NIFTY50, '2024-01-01', '2026-06-01',
        '🔬 WALK-FORWARD: Out-of-sample (2024-2026)'
    )

    # --- SAVE RESULTS ---
    if not sr_full.empty:
        sr_full.to_csv('portfolio_full_results.csv', index=False)
        print("\n  📁 Saved → portfolio_full_results.csv")

    # --- FINAL VERDICT ---
    print(f"\n{'='*55}")
    print("  PRODUCTION READINESS VERDICT")
    print(f"{'='*55}")
    if not all_df_full.empty:
        t = len(all_df_full)
        pf_val = all_df_full[all_df_full['pnl']>0]['pnl'].sum() / max(abs(all_df_full[all_df_full['pnl']<0]['pnl'].sum()), 1)
        wr = all_df_full['win'].mean() * 100
        grade = sum([t > 100, pf_val > 1.5, wr > 50])
        print(f"  Score: {grade}/3")
        if grade == 3:
            print("  ✅ READY for paper trading!")
        elif grade == 2:
            print("  ⚠️  Optimize further before paper trading")
        else:
            print("  ❌ Not ready — improve strategy first")
    print(f"{'='*55}\n")
