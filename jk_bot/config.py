"""
JK LIVE Bot - settings.
Strategy: Trend Breakout (Weekly + 4H trend agree, H1 breaks out) + ML confirmation.
"""

BOT_NAME = "JK LIVE BOT"

# ---------------- Symbols (Yahoo Finance tickers) ----------------
# digits: decimals shown in Telegram   spread: typical spread in price units (used in training/backtest)
SYMBOLS = {
    "XAUUSD": dict(yf="GC=F", digits=4, spread=0.30),
    "US30":   dict(yf="YM=F", digits=2, spread=2.0),
    # "US500":  dict(yf="ES=F", digits=2, spread=0.50),
    # "GBPUSD": dict(yf="GBPUSD=X", digits=5, spread=0.00012),
}

# ---------------- Data ----------------
ENTRY_INTERVAL = "1h"
ENTRY_PERIOD = "60d"        # H1 history downloaded on every live check
BIAS_PERIOD = "2y"          # daily history (used to build the weekly trend)
TRAIN_PERIOD_H1 = "730d"    # max hourly history Yahoo allows (used for ML training)
TRAIN_PERIOD_D1 = "5y"

# ---------------- Trend filters ----------------
W_EMA = 20                  # Weekly trend: weekly close vs EMA20, EMA20 rising/falling
W_SLOPE_BARS = 2
H4_EMA = 50                 # 4H trend: 4H close vs EMA50, EMA50 rising/falling
H4_SLOPE_BARS = 3

# ---------------- Breakout setup (H1) ----------------
BREAKOUT_BARS = 20          # LONG: H1 close above the highest high of the previous 20 candles
ATR_PERIOD = 14
RSI_PERIOD = 14
MAX_ATR_PERCENTILE = 0.97   # skip extreme-volatility candles
SESSION_UTC = None          # e.g. (7, 17) = only candles opening 07:00-16:59 UTC

# ---------------- Stop loss / take profit ----------------
SL_ATR = 1.5                # SL = 1.5 x ATR(14) from entry
RR = 2.0                    # TP = RR x stop distance
MAX_SIGNAL_BARS = 48        # signal expires after 48 H1 candles
# (used by trade_manager.py - single target, no partials)
TP1_R = RR
TP2_R = RR
USE_PARTIALS = False

# ---------------- Machine learning ----------------
ML_THRESHOLD = 0.55         # only send signals with ML prob >= this
MODEL_PATH = "models/jk_meta_model.joblib"
RETRAIN_DAYS = 7            # live bot retrains automatically when the model is older than this
TRAIN_START_FRACTION = 0.5  # walk-forward: first 50% of setups = initial training set
WF_FOLDS = 5                # remaining 50% is predicted out-of-sample in 5 steps

# ---------------- Bot behaviour ----------------
RUN_AT_MINUTE = 2           # check every hour at hh:02 UTC
STATE_FILE = "jk_state.json"
SEND_STARTUP_MESSAGE = True


def P(symbol, name):
    """Per-symbol override: put any setting above (UPPERCASE) inside a symbol's dict in SYMBOLS."""
    return SYMBOLS.get(symbol, {}).get(name, globals()[name])