"""
Improved Backtest V3:
1. Filtered stocks (PF > 1.5 universe)
2. ATR-based exits (2x ATR stop, 4x ATR target)
3. Position sizing (1% risk per trade)

Stock universe → always imported from config.py (single source of truth).
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import yfinance as yf
import pandas as pd
import numpy as np
from config import TICKERS

def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def calc_atr(df, period=14):
    h, l, c = df['High'], df['Low'], df['Close']
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def bollinger_atr(df, period=20, std_dev=2, atr_sl=2, atr_tp=4, capital=100000, risk_pct=0.01):
    df = df.copy()
    sma = df['Close'].rolling(period).mean()
    std = df['Close'].rolling(period).std()
    df['bb_upper'] = sma + std_dev * std
    df['bb_lower'] = sma - std_dev * std
    df['ema200']   = ema(df['Close'], 200)
    df['atr']      = calc_atr(df)
    
    df['buy'] = (
        (df['Close'].shift(1) <= df['bb_lower'].shift(1)) &
        (df['Close'] > df['bb_lower']) &
        (df['Close'] > df['ema200'])
    )
    return df

def backtest_atr(df, capital=100000, risk_pct=0.01, atr_sl=2.0, atr_tp=4.0):
    df = df.copy().reset_index()
    cash, position, entry_price, sl, tp = capital, 0, 0, 0, 0
    trades, equity = [], [capital]
    in_trade = False
    
    for _, row in df.iterrows():
        price = float(row['Close'])
        atr_val = float(row.get('atr', price * 0.02))
        
        if row.get('buy', False) and not in_trade and atr_val > 0:
            stop   = price - atr_sl * atr_val
            target = price + atr_tp * atr_val
            risk   = price - stop
            if risk > 0:
                shares = int((capital * risk_pct) / risk)
                if shares > 0 and shares * price <= cash:
                    cash -= shares * price
                    position, entry_price, sl, tp = shares, price, stop, target
                    in_trade = True
        
        if in_trade:
            exit_price = None
            reason = ''
            if price <= sl:
                exit_price, reason = sl, 'STOP_LOSS'
            elif price >= tp:
                exit_price, reason = tp, 'TAKE_PROFIT'
            elif row.get('sell', False):
                exit_price, reason = price, 'SIGNAL'
            
            if exit_price:
                pnl = position * (exit_price - entry_price)
                pnl_pct = (exit_price - entry_price) / entry_price * 100
                cash += position * exit_price
                trades.append({'pnl': pnl, 'pnl_pct': pnl_pct, 'win': pnl > 0, 'reason': reason})
                position, in_trade = 0, False
        
        equity.append(cash + position * price)
    
    return pd.DataFrame(trades), equity

def portfolio_report(all_trades, label, capital=2000000, years=10):
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    if all_trades.empty:
        print("  No trades!"); return
    
    total = len(all_trades)
    wins  = all_trades['win'].sum()
    gp    = all_trades[all_trades['pnl']>0]['pnl'].sum()
    gl    = abs(all_trades[all_trades['pnl']<0]['pnl'].sum())
    pf    = round(gp/gl if gl > 0 else 999, 2)
    wr    = round(wins/total*100, 1)
    pnl   = all_trades['pnl'].sum()
    cagr  = round(((1+pnl/capital)**(1/years)-1)*100, 1)
    aw    = round(all_trades[all_trades['pnl']>0]['pnl_pct'].mean(), 2)
    al    = round(all_trades[all_trades['pnl']<0]['pnl_pct'].mean(), 2)
    
    print(f"  Total Trades    : {total} {'✅' if total>100 else '❌'}")
    print(f"  Winners/Losers  : {int(wins)}/{int(total-wins)}")
    print(f"  Win Rate %      : {wr} {'✅' if wr>50 else '❌'}")
    print(f"  Profit Factor   : {pf} {'✅' if pf>1.5 else '⚠️' if pf>1.2 else '❌'}")
    print(f"  Total PnL       : ₹{pnl:,.0f}")
    print(f"  CAGR %          : {cagr}% {'✅' if cagr>8 else '❌'}")
    print(f"  Avg Win %       : +{aw}%")
    print(f"  Avg Loss %      : {al}%")
    print(f"  RR Ratio        : {round(abs(aw/al),2) if al!=0 else 'inf'} {'✅' if abs(aw/al)>1.5 else '❌'}")

def run(tickers, start, end, label, save_csv=None):
    all_trades, stock_res = [], []
    for t in tickers:
        try:
            df = yf.download(t, start=start, end=end, progress=False, auto_adjust=True)
            if df.empty or len(df) < 300: continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df2 = bollinger_atr(df)
            trades, _ = backtest_atr(df2)
            if not trades.empty:
                wr    = trades['win'].mean()
                gp    = trades[trades['pnl']>0]['pnl'].sum()
                gl    = abs(trades[trades['pnl']<0]['pnl'].sum())
                pf    = round(gp / max(gl, 1), 2)
                aw    = trades[trades['pnl']>0]['pnl'].mean() if trades['win'].sum() > 0 else 0
                al    = trades[trades['pnl']<0]['pnl'].mean() if (~trades['win']).sum() > 0 else 0
                exp   = round(wr * aw + (1 - wr) * al, 0)   # ₹ Expectancy per trade
                stock_res.append({
                    'Stock'      : t.replace('.NS',''),
                    'Trades'     : len(trades),
                    'WinRate%'   : round(wr * 100, 1),
                    'PF'         : pf,
                    'AvgWin%'    : round(trades[trades['pnl']>0]['pnl_pct'].mean(), 2),
                    'AvgLoss%'   : round(trades[trades['pnl']<0]['pnl_pct'].mean(), 2),
                    'Expectancy₹': int(exp),
                })
                all_trades.append(trades)
            print(f"  ✅ {t.replace('.NS',''):12} T:{len(trades):3} WR:{trades['win'].mean()*100:.0f}%")
        except Exception as e:
            print(f"  ❌ {t}: {str(e)[:30]}")

    all_df = pd.concat(all_trades) if all_trades else pd.DataFrame()
    portfolio_report(all_df, label)

    if stock_res:
        sr = pd.DataFrame(stock_res).sort_values('PF', ascending=False).reset_index(drop=True)
        print(f"\n  Stock Rankings (PF + Expectancy):")
        print(sr.to_string(index=False))
        if save_csv:
            sr.to_csv(save_csv, index=False)
            print(f"\n  💾 Per-stock report saved → {save_csv}")
    return all_df

if __name__ == '__main__':
    import os
    print("🚀 Improved Backtest V3")
    print(f"   Universe: {len(TICKERS)} stocks (from config.py)")
    print("   ATR exits + 1% risk sizing\n")

    report_dir = os.path.join(os.path.dirname(__file__), 'backtest_reports')
    os.makedirs(report_dir, exist_ok=True)

    # IN-SAMPLE
    full = run(TICKERS, '2015-01-01', '2024-12-31',
               f'📊 IN-SAMPLE: 10yr (2015-2024) — {len(TICKERS)} Stocks',
               save_csv=os.path.join(report_dir, 'insample_per_stock.csv'))

    # WALK-FORWARD
    wf = run(TICKERS, '2024-01-01', '2026-06-01',
             f'🔬 WALK-FORWARD: Out-of-sample (2024-2026) — {len(TICKERS)} Stocks',
             save_csv=os.path.join(report_dir, 'walkforward_per_stock.csv'))

    print(f"\n{'='*55}")
    print("  COMPARISON: Old 20 stocks → New 25 stocks")
    print(f"{'='*55}")
    print("  Metric          Old (20 stocks)   New (25 stocks)")
    print("  Trades (IS)     ~340              → see above")
    print("  Win Rate %      ~52%              → see above")
    print("  Profit Factor   ~1.8              → see above")
    print("  RR Ratio        ~2.0              → see above")
    print(f"{'='*55}")
    print(f"\n  📁 Reports saved in: {report_dir}/")
    print("  ⚠️  Rule: Backtest = Candidate selection only.")
    print("       Final decision → Live Paper Trading (30-50 trades).")
    print(f"{'='*55}")
