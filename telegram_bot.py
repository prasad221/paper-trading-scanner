"""
Telegram Alert Bot
==================
Signal vachinappudu message pampistundi.
Broker API ledu — pure notification only.

Setup (one-time, 2 minutes):
  1. Telegram lo @BotFather → /newbot → token copy
  2. Nee bot tho oka message pampu
  3. https://api.telegram.org/bot<TOKEN>/getUpdates → chat_id telusuko
  4. config.py lo TELEGRAM_TOKEN + TELEGRAM_CHAT_ID set cheyyi
  5. TELEGRAM_ENABLED = True cheyyi
"""

import requests
from datetime import datetime
from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, TELEGRAM_ENABLED


def _strip_html(text: str) -> str:
    """Remove HTML tags for clean terminal printing."""
    import re
    clean = re.sub(r'<[^>]+>', '', text)
    clean = clean.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
    return clean.strip()

def _send(text: str) -> bool:
    """Raw message sender. Returns True on success."""
    if not TELEGRAM_ENABLED:
        preview = _strip_html(text).split('\n')[0]   # first line only
        print(f"  [Telegram OFF] {preview}")
        return False
    if 'YOUR_' in TELEGRAM_TOKEN or 'YOUR_' in TELEGRAM_CHAT_ID:
        print("  ⚠️  Telegram config.py lo set cheyyaledu — skipping alert.")
        return False
    try:
        url  = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        resp = requests.post(url, data={
            'chat_id':    TELEGRAM_CHAT_ID,
            'text':       text,
            'parse_mode': 'HTML'
        }, timeout=10)
        return resp.status_code == 200
    except Exception as e:
        print(f"  ❌ Telegram error: {e}")
        return False


# ─────────────────────────────────────────────────────────
#  Alert Templates
# ─────────────────────────────────────────────────────────

def alert_buy_signal(stock: str, price: float, sl: float,
                     target: float, atr: float, shares: int,
                     risk_amt: float):
    """New BUY signal alert."""
    rr    = round((target - price) / (price - sl), 2) if price != sl else 0
    pct_sl = round((sl - price) / price * 100, 2)
    pct_tp = round((target - price) / price * 100, 2)
    msg = (
        f"🟢 <b>PAPER TRADE — BUY SIGNAL</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📌 Stock   : <b>{stock}</b>\n"
        f"💰 Entry   : ₹{price:,.2f}\n"
        f"🛑 Stop    : ₹{sl:,.2f}  ({pct_sl:.1f}%)\n"
        f"🎯 Target  : ₹{target:,.2f}  (+{pct_tp:.1f}%)\n"
        f"📊 RR      : 1:{rr}\n"
        f"📦 Shares  : {shares}\n"
        f"⚠️  Risk    : ₹{risk_amt:,.0f}\n"
        f"📅 Date    : {datetime.now().strftime('%d %b %Y %H:%M')}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<i>Paper Trade — No real money</i>"
    )
    return _send(msg)


def alert_exit(stock: str, entry: float, exit_price: float,
               pnl: float, pct: float, reason: str, shares: int):
    """Position closed alert."""
    icon = "✅" if pnl > 0 else "❌"
    reason_map = {
        'STOP_LOSS':   '🛑 Stop Loss hit',
        'TARGET_HIT':  '🎯 Target hit',
        'SELL_SIGNAL': '📉 Sell signal'
    }
    msg = (
        f"{icon} <b>PAPER TRADE — EXIT</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📌 Stock   : <b>{stock}</b>\n"
        f"📤 Exit    : ₹{exit_price:,.2f}\n"
        f"📥 Entry   : ₹{entry:,.2f}\n"
        f"📊 P&L     : ₹{pnl:+,.0f}  ({pct:+.1f}%)\n"
        f"📦 Shares  : {shares}\n"
        f"🔖 Reason  : {reason_map.get(reason, reason)}\n"
        f"📅 Date    : {datetime.now().strftime('%d %b %Y %H:%M')}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<i>Paper Trade — No real money</i>"
    )
    return _send(msg)


def alert_daily_summary(date: str, open_pos: int,
                        total_trades: int, win_rate: float,
                        total_pnl: float, pf: float):
    """Daily end-of-day summary."""
    pnl_icon = "📈" if total_pnl >= 0 else "📉"
    msg = (
        f"📋 <b>PAPER TRADE — DAILY SUMMARY</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📅 Date       : {date}\n"
        f"🔓 Open Pos   : {open_pos}\n"
        f"📊 Total Trades: {total_trades}\n"
        f"✅ Win Rate   : {win_rate:.1f}%\n"
        f"⚖️  Profit Factor: {pf:.2f}\n"
        f"{pnl_icon} Total P&L  : ₹{total_pnl:+,.0f}\n"
        f"━━━━━━━━━━━━━━━━━━━━"
    )
    return _send(msg)


def alert_no_signals(date: str):
    """No signals today."""
    msg = (
        f"📭 <b>PAPER TRADE SCAN</b>\n"
        f"📅 {date}\n"
        f"No new BUY signals today.\n"
        f"<i>Markets scanned: {date}</i>"
    )
    return _send(msg)


# ─────────────────────────────────────────────────────────
#  Quick test
# ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Testing Telegram bot setup...")
    ok = _send("✅ Paper Trading Bot — Test message from setup!")
    if ok:
        print("  ✅ Message sent! Check Telegram.")
    else:
        print("  ⚠️  Telegram OFF or not configured.")
        print("\n  Setup steps:")
        print("  1. @BotFather → /newbot → get token")
        print("  2. Bot tho ek message pampu")
        print("  3. api.telegram.org/bot<TOKEN>/getUpdates → chat_id telusuko")
        print("  4. config.py lo TELEGRAM_TOKEN + TELEGRAM_CHAT_ID fill cheyyi")
        print("  5. TELEGRAM_ENABLED = True cheyyi")
        print("  6. python telegram_bot.py run cheyyi")
