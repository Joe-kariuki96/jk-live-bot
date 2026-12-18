"""
JK LIVE Bot - settings.
Two strategies run side by side, each with its own ML model:
  TB  = Trend Breakout      (H1, Weekly + 4H trend, H1 breakout, market entry)
  ICT = ICT Kill Zone Reversal (M15, liquidity sweep in London/NY kill zone + MSS + FVG CE limit entry)
"""

BOT_NAME = "JK LIVE BOT"

# ---------------- Symbols ----------------
# yf: Yahoo ticker (live)   duka: Dukascopy id (ICT training data)
# digits: decimals shown in Telegram   spread: typical spread in price units (used in training)
SYMBOLS = {
    "XAUUSD": dict(yf="GC=F", duka="xauusd", digits=4, spread=0.30),
    "US30":   dict(yf="YM=F", duka="usa30idxusd", digits=2, spread=2.0),
    # "US500":  dict(yf="ES=F", duka="usa500idxusd", digits=2, spread=0.50),
}

# Turn a strategy on/off
# ICT is OFF: it lost money out-of-sample in train_ict.py (avg R -0.33 at threshold 0.55).
# Switch it back to True only after train_ict.py shows a positive avg R with ML.
STRATEGIES = {"TB": True, "ICT": False}
MODEL_NAMES = {"TB": "Trend Breakout", "ICT": "ICT Kill Zone Reversal"}

# ---------------- Data ----------------
ENTRY_INTERVAL = "1h"
ENTRY_PERIOD = "60d"        # H1 history downloaded on every live check
BIAS_PERIOD = "2y"          # daily history (used to build the weekly trend)
TRAIN_PERIOD_H1 = "730d"    # max hourly history Yahoo allows (TB training)
TRAIN_PERIOD_D1 = "5y"

# ================= Strategy 1: Trend Breakout (TB) =================
W_EMA = 20                  # Weekly trend: weekly close vs EMA20, EMA20 rising/falling
W_SLOPE_BARS = 2
H4_EMA = 50                 # 4H trend: 4H close vs EMA50, EMA50 rising/falling
H4_SLOPE_BARS = 3
BREAKOUT_BARS = 20          # LONG: H1 close above the highest high of the previous 20 candles
ATR_PERIOD = 14
RSI_PERIOD = 14
MAX_ATR_PERCENTILE = 0.97   # skip extreme-volatility candles
SESSION_UTC = None          # e.g. (7, 17) = only candles opening 07:00-16:59 UTC
SL_ATR = 1.5                # SL = 1.5 x ATR(14) from entry
RR = 2.0                    # TP = RR x stop distance
MAX_SIGNAL_BARS = 48        # TB signal expires after 48 H1 candles
TP1_R = RR                  # (trade_manager: single target, no partials)
TP2_R = RR
USE_PARTIALS = False
ML_THRESHOLD = 0.55
MODEL_PATH = "models/jk_meta_model.joblib"
RETRAIN_DAYS = 7            # TB model retrains automatically (Yahoo data) when older than this
TRAIN_START_FRACTION = 0.5  # walk-forward: first 50% of setups = initial training set
WF_FOLDS = 5

# ================= Strategy 2: ICT Kill Zone Reversal (ICT) =================
ICT_TZ = "America/New_York"         # all ICT times are New York local time (handles daylight saving)
ICT_INTERVAL = "15m"
ICT_PERIOD = "60d"                  # Yahoo allows 60 days of 15m candles (live only)
ICT_ASIA_START = 19                 # Asian range = 19:00 - 24:00 NY the evening before
ICT_KILLZONES = {"London KZ": (2, 5), "NY KZ": (7, 10)}   # NY hours [start, end)
ICT_SWING = 2                       # swing high/low = higher/lower than 2 candles each side
ICT_MSS_WINDOW = 12                 # MSS must come within 12 M15 candles (3h) of the sweep
ICT_MSS_AFTER_KZ = 4                # ... and at most 4 candles after the kill zone ends
ICT_DISP_ATR = 1.0                  # displacement candle body >= 1.0 x ATR(14)
ICT_SL_BUFFER_ATR = 0.1             # SL = beyond the sweep extreme + 0.1 x ATR
ICT_MIN_RISK_ATR = 0.5
ICT_MAX_RISK_ATR = 4.0
ICT_MIN_RR = 2.0                    # target = opposite liquidity, at least 2R ...
ICT_MAX_RR = 4.0                    # ... capped at 4R
ICT_FILL_BARS = 8                   # limit order valid for 8 M15 candles (2h), then cancel
ICT_MAX_HOLD_BARS = 32              # close at market after 32 M15 candles (8h) in the trade
ICT_ML_THRESHOLD = 0.55
ICT_MODEL_PATH = "models/ict_meta_model.joblib"
ICT_DATA_DIR = "ict_data"           # Dukascopy M15 CSV files go here (see train_ict.py)
ICT_FRESH_MINUTES = 45              # only send an ICT setup if its MSS candle closed within this time

# ---------------- Bot behaviour ----------------
RUN_AT_MINUTE = 2           # local loop mode: check every hour at hh:02 UTC
STATE_FILE = "jk_state.json"
SEND_STARTUP_MESSAGE = True


def P(symbol, name):
    """Per-symbol override: put any setting above (UPPERCASE) inside a symbol's dict in SYMBOLS."""
    return SYMBOLS.get(symbol, {}).get(name, globals()[name])