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
H4_EMA = 50                 #