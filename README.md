# JK LIVE BOT

A live trading-signal bot. It pulls **Yahoo Finance** data every hour and sends **BUY/SELL signals
with Entry, Stop Loss, TP1, TP2 and lot size** to Telegram. It then follows every signal and
alerts you when TP1, TP2, the stop loss or break-even is hit.

It is a separate project from the LAWI bot (own folder, own Telegram bot, own settings).

> ⚠️ Signals are educational, not financial advice. Run the backtest and follow the signals on a demo
> account before trading them with real money.

---

## 1. How it decides (strategy)

Timeframe **H1**, filtered by the **D1** trend. A **BUY** is sent when an H1 candle closes with:

| # | Rule | Purpose |
|---|---|---|
| 1 | Yesterday's daily close > EMA50 and EMA50 rising | trade with the big trend |
| 2 | H1 EMA50 > EMA200 | the hourly trend agrees |
| 3 | Price touched the H1 EMA20 in the last 3 candles | enter on a pullback (discount), not at the top |
| 4 | Bullish candle closing above EMA20 **and** the previous candle's high | momentum has returned |
| 5 | RSI(14) between 50 and 70 | strong but not overbought |
| 6 | ATR below its 95th percentile | avoid chaotic/news spikes |

A **SELL** is the mirror image.

**Stop loss and take profit (ATR based):**
- **SL** = entry ∓ 1.5 × ATR(14)
- **TP1** = 1R. When it's hit, the bot tells you to close half and move SL to break-even
- **TP2** = 2R
- The signal expires after 48 H1 candles

**Lot size** = (account × risk %) ÷ (SL distance × contract size)

## 2. Example Telegram signal

```
JK LIVE BOT
🟢 BUY XAUUSD  (H1)
🕐 Candle: 2026-12-09 13:00 UTC

📍 Entry: 2,650.40
🛑 Stop Loss: 2,634.86  (15.54 away)
🎯 TP1: 2,665.94  (+15.54, 1R)
🎯 TP2: 2,681.48  (+31.08, 2R)

💰 Risk 1% = $100 on $10,000 → ~0.06 lots
📊 D1 trend up · H1 EMA50 > EMA200 · pullback to EMA20 · RSI 57
```
Then the bot sends updates such as `✅ TP1 hit … move stop loss to break-even`, `🏆 TP2 hit`, `❌ Stop loss hit`.

## 3. Setup

**a) Create the Telegram bot (2 minutes)**
1. In Telegram, open **@BotFather** → `/newbot` → name it `JK LIVE BOT` → copy the **token**.
2. Send any message to your new bot (or add it to your channel as an admin).
3. Open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser and copy the `chat` → `id`.
   For a channel the id starts with `-100…`.

**b) Install**
```bash
cd C:\Users\User\Desktop\jk_live_bot
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # put your JK token and chat id inside
python main.py --test         # you should receive a test message
```

**c) Backtest first**
```bash
python backtest.py
```
This uses about 2 years of H1 data from Yahoo and prints trades, win rate, average R, profit factor and max
drawdown for each symbol. It saves `backtest_results/trades.csv`. The backtest uses exactly the same code as
the live bot. Aim for profit factor > 1.2 and a drawdown you can live with before trusting the signals.

**d) Run live**
```bash
python main.py            # runs forever, checks at hh:02 UTC every hour
```
Or use Windows Task Scheduler with `run_jk_bot.bat` (runs `main.py --once`) every hour at minute 2.

Useful commands:
```bash
python main.py --status   # open signals + win rate / total R so far
python main.py --once     # single check
```

## 4. Settings (`jk_bot/config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `SYMBOLS` | XAUUSD (`GC=F`), US500 (`ES=F`) | add GBPUSD, US30, etc. (examples inside) |
| `SL_ATR` | 1.5 | stop distance in ATRs |
| `TP1_R`, `TP2_R` | 1.0, 2.0 | targets in multiples of risk |
| `RSI_LONG_RANGE` | (50, 70) | momentum filter |
| `ACCOUNT_SIZE`, `RISK_PCT` | 10 000, 1 % | for the lot-size line |
| `contract_size` | gold 100, US500 1 | **check your broker's contract specification** |

## 5. Important notes

- **Yahoo vs your broker's price.** `GC=F` is gold *futures*, which usually trade a few dollars above spot
  XAUUSD. `ES=F` is S&P futures. The SL/TP **distances** are what matter: if your broker shows a different
  price, apply the same distances from your own entry. The message reminds you of this.
- **Yahoo delay.** Futures data on Yahoo can be delayed up to ~10 minutes. That's fine for H1 signals, but
  treat the entry as "around this price".
- **One signal per symbol at a time.** A new signal for a symbol is only sent after the previous one closes.
- `jk_state.json` stores open signals and results. Don't delete it while signals are open.

## 6. Files

| File | Purpose |
|---|---|
| `main.py` | live loop: data → track open signals → new signals → Telegram |
| `backtest.py` | tests the same rules on ~2 years of H1 data |
| `jk_bot/config.py` | all settings |
| `jk_bot/data.py` | Yahoo Finance download; drops the unfinished candle |
| `jk_bot/indicators.py` | EMA, RSI, ATR |
| `jk_bot/strategy.py` | signal rules, SL/TP levels, lot size |
| `jk_bot/trade_manager.py` | TP1 / break-even / TP2 / SL / expiry logic |
| `jk_bot/telegram_bot.py` | message formatting and sending |
| `.github/workflows/jk_live_bot.yml` | optional: run hourly on GitHub Actions (PC can be off) |
