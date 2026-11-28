"""
Run Backtests — Main Entry Point
Usage: python run_backtest.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import yfinance as yf
from strategies import apply_strategy, STRATEGIES
from backtester  import backtest, print_report


def run_single(ticker, strategy_name, years=3, **kwargs):
    """Backtest one strategy on one stock"""
    print(f'\n📊 Fetching {ticker} data ({years} years)...')
    df = yf.download(ticker, period=f'{years}y', progress=False)
    if df.empty:
        print(f'❌ No data for {ticker}')
        return

    df.columns = df.columns.get_level_values(0)  # flatten multi-index
    df, label = apply_strategy(strategy_name, df, **kwargs)
    trades, metrics, equity = backtest(df)
    print_report(metrics, label, ticker)

    if not trades.empty:
        print('\nRecent Trades (last 5):')
        print(trades.tail()[['entry_price','exit_price','pnl_pct','reason','win']].to_string())

    return metrics


def run_all_strategies(ticker, years=3):
    """Compare all strategies on one stock"""
    print(f'\n{"="*60}')
    print(f'  STRATEGY COMPARISON — {ticker} ({years} years)')
    print(f'{"="*60}')

    df_raw = yf.download(ticker, period=f'{years}y', progress=False)
    if df_raw.empty:
        print(f'❌ No data for {ticker}')
        return

    df_raw.columns = df_raw.columns.get_level_values(0)
    results = []

    for name, (fn, label) in STRATEGIES.items():
        try:
            df = fn(df_raw.copy())
            trades, metrics, _ = backtest(df)
            if not trades.empty:
                results.append({
                    'Strategy'     : label,
                    'Trades'       : metrics['total_trades'],
                    'Win Rate %'   : metrics['win_rate'],
                    'Return %'     : metrics['total_return'],
                    'Profit Factor': metrics['profit_factor'],
                    'Max DD %'     : metrics['max_drawdown'],
                    'Sharpe'       : metrics['sharpe_ratio'],
                })
        except Exception as e:
            print(f'  ⚠️  {label}: {e}')

    if results:
        import pandas as pd
        df_res = pd.DataFrame(results).sort_values('Return %', ascending=False)
        print(df_res.to_string(index=False))
        best = df_res.iloc[0]['Strategy']
        print(f'\n🏆 Best Strategy: {best}')


if __name__ == '__main__':
    # ── Change these ─────────────────────────
    TICKER    = 'TCS.NS'     # NSE: TCS.NS, INFY.NS, RELIANCE.NS etc
    STRATEGY  = 'rsi_ema_combo'  # See STRATEGIES dict in strategies.py
    YEARS     = 3
    # ─────────────────────────────────────────

    if '--all' in sys.argv:
        run_all_strategies(TICKER, YEARS)
    else:
        run_single(TICKER, STRATEGY, YEARS)

    print('\n💡 Run with --all flag to compare all strategies:')
    print('   python run_backtest.py --all')
