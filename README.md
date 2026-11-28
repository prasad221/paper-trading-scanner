# Paper-Trading Scanner

A daily scanner that scores stocks using an EMA200 trend filter and Bollinger Band distance, logs paper trades, and sends buy signals to Telegram.

## Files
- `strategies.py`: EMA, RSI, MACD, Bollinger, ATR and strategy functions
- `paper_trade.py`: the daily scan and trade logging
- `backtester.py`, `portfolio_backtest.py`: backtests
- `dashboard.py`: Streamlit dashboard
- `telegram_bot.py`: alert delivery

## Setup
```bash
pip install pandas numpy yfinance streamlit requests
export TELEGRAM_TOKEN=...
export TELEGRAM_CHAT_ID=...
python3 paper_trade.py
streamlit run dashboard.py
```
Schedule it with cron after market close, for example `5 16 * * 1-5`.

> Paper trading only. Not financial advice.
