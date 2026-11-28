"""
Backtesting Engine
Win Rate, Drawdown, Profit Factor, Sharpe Ratio
"""

import pandas as pd
import numpy as np


def backtest(df, initial_capital=100000, position_size=0.95,
             stop_loss_pct=0.05, take_profit_pct=0.15):
    """
    Simulate trades from buy/sell signals.
    df must have 'buy' and 'sell' boolean columns.
    """
    df = df.copy().reset_index()
    cash        = initial_capital
    position    = 0       # shares held
    entry_price = 0
    trades      = []
    equity_curve= [initial_capital]

    in_trade = False

    for i, row in df.iterrows():
        price = float(row['Close'])

        # Entry
        if row.get('buy', False) and not in_trade:
            shares = int((cash * position_size) / price)
            if shares > 0:
                cost        = shares * price
                cash       -= cost
                position    = shares
                entry_price = price
                in_trade    = True

        # Exit — sell signal OR stop loss OR take profit
        if in_trade:
            pnl_pct = (price - entry_price) / entry_price
            hit_sl  = pnl_pct <= -stop_loss_pct
            hit_tp  = pnl_pct >= take_profit_pct
            sell_sig= row.get('sell', False)

            if sell_sig or hit_sl or hit_tp:
                proceeds = position * price
                cash    += proceeds
                pnl      = proceeds - (position * entry_price)
                reason   = 'SELL' if sell_sig else ('STOP_LOSS' if hit_sl else 'TAKE_PROFIT')
                trades.append({
                    'date'       : row.get('Date', row.get('Datetime', i)),
                    'entry_price': round(entry_price, 2),
                    'exit_price' : round(price, 2),
                    'shares'     : position,
                    'pnl'        : round(pnl, 2),
                    'pnl_pct'    : round(pnl_pct * 100, 2),
                    'reason'     : reason,
                    'win'        : pnl > 0
                })
                position    = 0
                in_trade    = False
                entry_price = 0

        equity = cash + position * price
        equity_curve.append(equity)

    # Close open position at end
    if in_trade and position > 0:
        last_price = float(df.iloc[-1]['Close'])
        proceeds   = position * last_price
        cash      += proceeds
        pnl        = proceeds - (position * entry_price)
        pnl_pct    = (last_price - entry_price) / entry_price
        trades.append({
            'date'       : df.iloc[-1].get('Date', 'END'),
            'entry_price': round(entry_price, 2),
            'exit_price' : round(last_price, 2),
            'shares'     : position,
            'pnl'        : round(pnl, 2),
            'pnl_pct'    : round(pnl_pct * 100, 2),
            'reason'     : 'END_OF_DATA',
            'win'        : pnl > 0
        })

    trades_df = pd.DataFrame(trades)
    metrics   = compute_metrics(trades_df, equity_curve, initial_capital)
    return trades_df, metrics, equity_curve


def compute_metrics(trades_df, equity_curve, initial_capital):
    if trades_df.empty:
        return {'error': 'No trades generated'}

    eq    = pd.Series(equity_curve)
    final = eq.iloc[-1]

    # Win rate
    wins     = trades_df['win'].sum()
    total    = len(trades_df)
    win_rate = wins / total * 100 if total > 0 else 0

    # Profit factor
    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss   = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    profit_factor= gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Max drawdown
    rolling_max = eq.cummax()
    drawdown    = (eq - rolling_max) / rolling_max * 100
    max_dd      = drawdown.min()

    # Returns
    total_return = (final - initial_capital) / initial_capital * 100
    avg_win      = trades_df[trades_df['win']]['pnl_pct'].mean() if wins > 0 else 0
    avg_loss     = trades_df[~trades_df['win']]['pnl_pct'].mean() if (total - wins) > 0 else 0

    # Sharpe (simplified, daily)
    returns    = eq.pct_change().dropna()
    sharpe     = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0

    return {
        'total_trades'   : total,
        'wins'           : int(wins),
        'losses'         : int(total - wins),
        'win_rate'       : round(win_rate, 1),
        'total_return'   : round(total_return, 2),
        'final_capital'  : round(final, 2),
        'profit_factor'  : round(profit_factor, 2),
        'max_drawdown'   : round(max_dd, 2),
        'avg_win_pct'    : round(avg_win, 2),
        'avg_loss_pct'   : round(avg_loss, 2),
        'sharpe_ratio'   : round(sharpe, 2),
        'gross_profit'   : round(gross_profit, 2),
        'gross_loss'     : round(gross_loss, 2),
    }


def print_report(metrics, strategy_name='', ticker=''):
    print(f'\n{"="*50}')
    print(f'  BACKTEST REPORT')
    if ticker:       print(f'  Stock    : {ticker}')
    if strategy_name:print(f'  Strategy : {strategy_name}')
    print(f'{"="*50}')
    print(f'  Total Trades   : {metrics.get("total_trades", 0)}')
    print(f'  Win Rate       : {metrics.get("win_rate", 0)}%')
    print(f'  Profit Factor  : {metrics.get("profit_factor", 0)}')
    print(f'  Total Return   : {metrics.get("total_return", 0)}%')
    print(f'  Max Drawdown   : {metrics.get("max_drawdown", 0)}%')
    print(f'  Sharpe Ratio   : {metrics.get("sharpe_ratio", 0)}')
    print(f'  Avg Win        : +{metrics.get("avg_win_pct", 0)}%')
    print(f'  Avg Loss       : {metrics.get("avg_loss_pct", 0)}%')
    print(f'  Final Capital  : ₹{metrics.get("final_capital", 0):,.0f}')

    # Rating
    wr = metrics.get("win_rate", 0)
    pf = metrics.get("profit_factor", 0)
    if wr >= 55 and pf >= 1.5:
        print(f'\n  ✅ GOOD STRATEGY — Worth testing in paper trading!')
    elif wr >= 45 and pf >= 1.2:
        print(f'\n  ⚠️  MODERATE — Optimize parameters before trading')
    else:
        print(f'\n  ❌ WEAK — Avoid this strategy for live trading')
    print(f'{"="*50}\n')
