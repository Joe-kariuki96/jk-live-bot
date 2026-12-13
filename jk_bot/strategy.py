"""
Trend Breakout setup + ML features.

LONG setup at the close of an H1 candle:
  1. Weekly trend bull : last COMPLETED weekly close > weekly EMA20 and EMA20 rising
  2. 4H trend bull     : last COMPLETED 4H close > 4H EMA50 and EMA50 rising
  3. Breakout          : H1 close > highest high of the previous BREAKOUT_BARS candles
  4. Volatility not extreme (and optional session filter)
SHORT is the mirror image.  SL = SL_ATR x ATR,  TP = RR x stop distance.

Every setup is then scored by the ML model (ml.py) using the features built here.
Only completed weekly / 4H candles are used, so there is no look-ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .indicators import atr, ema, rsi

OHLC = dict(open="first", high="max", low="min", close="last")

FEATURES = [
    "direction", "atr_pct", "atr_pctl", "atr_ratio", "rsi_dir",
    "dist_ema20", "dist_ema50", "dist_ema200", "breakout_strength", "range_width",
    "body", "wick_against", "ret_4", "ret_24", "ret_120",
    "h4_dist", "h4_slope", "w_dist", "w_slope", "hour", "dow",
]


def weekly_trend(d1: pd.DataFrame) -> pd.DataFrame:
    w = d1.resample("W").agg(OHLC).dropna()           # labelled by the week's last day (Sunday)
    e = ema(w["close"], C.W_EMA)
    slope = e - e.shift(C.W_SLOPE_BARS)
    out = pd.DataFrame(index=w.index)
    out["w_bias"] = 0
    out.loc[(w["close"] > e) & (slope > 0), "w_bias"] = 1
    out.loc[(w["close"] < e) & (slope < 0), "w_bias"] = -1
    out["w_dist"] = w["close"] / e - 1
    out["w_slope"] = slope / e
    return out


def h4_trend(h1: pd.DataFrame) -> pd.DataFrame:
    h4 = h1.resample("4h").agg(OHLC).dropna()
    e = ema(h4["close"], C.H4_EMA)
    slope = e - e.shift(C.H4_SLOPE_BARS)
    a = atr(h4, C.ATR_PERIOD)
    out = pd.DataFrame(index=h4.index + pd.Timedelta(hours=4))   # index = time the 4H candle CLOSES
    out["h4_bias"] = 0
    out.loc[((h4["close"] > e) & (slope > 0)).values, "h4_bias"] = 1
    out.loc[((h4["close"] < e) & (slope < 0)).values, "h4_bias"] = -1
    out["h4_dist"] = ((h4["close"] - e) / a).values
    out["h4_slope"] = (slope / a).values
    return out


def compute(h1: pd.DataFrame, d1: pd.DataFrame, symbol: str | None = None) -> pd.DataFrame:
    P = lambda name: C.P(symbol, name)
    df = h1.copy()
    c, h, l, o = df["close"], df["high"], df["low"], df["open"]
    a = atr(df, P("ATR_PERIOD"))
    df["atr"] = a
    df["atr_pctl"] = a.rolling(500, min_periods=100).rank(pct=True)
    df["atr_ratio"] = atr(df, 10) / atr(df, 50)
    df["rsi"] = rsi(c, P("RSI_PERIOD"))
    for n in (20, 50, 200):
        df[f"ema{n}"] = ema(c, n)
    n = P("BREAKOUT_BARS")
    df["prior_high"] = h.rolling(n).max().shift(1)
    df["prior_low"] = l.rolling(n).min().shift(1)

    # 4H trend: last 4H candle that has CLOSED by the time this H1 candle closes
    close_time = df.index + pd.Timedelta(hours=1)
    h4 = h4_trend(h1)
    m4 = h4.reindex(close_time, method="ffill")
    for col in h4.columns:
        df[col] = m4[col].values

    # Weekly trend: last weekly candle that finished BEFORE this candle's day
    day = df.index.tz_convert("UTC").tz_localize(None).normalize()
    wk = weekly_trend(d1).reindex(day - pd.Timedelta(seconds=1), method="ffill")
    for col in wk.columns:
        df[col] = wk[col].values

    ok = df["atr_pctl"].fillna(0) < P("MAX_ATR_PERCENTILE")
    session = P("SESSION_UTC")
    if session:
        hrs = df.index.tz_convert("UTC").hour
        ok &= pd.Series((hrs >= session[0]) & (hrs < session[1]), index=df.index)

    long_ok = (df["w_bias"] == 1) & (df["h4_bias"] == 1) & (c > df["prior_high"]) & ok
    short_ok = (df["w_bias"] == -1) & (df["h4_bias"] == -1) & (c < df["prior_low"]) & ok
    df["signal"] = 0
    df.loc[long_ok, "signal"] = 1
    df.loc[short_ok, "signal"] = -1
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    """ML features for every row, oriented in the direction of the setup (so longs and shorts share one model)."""
    d = df["signal"].replace(0, 1).astype(float)
    a, c = df["atr"], df["close"]
    f = pd.DataFrame(index=df.index)
    f["direction"] = df["signal"]
    f["atr_pct"] = a / c
    f["atr_pctl"] = df["atr_pctl"]
    f["atr_ratio"] = df["atr_ratio"]
    f["rsi_dir"] = (df["rsi"] - 50) * d
    for n in (20, 50, 200):
        f[f"dist_ema{n}"] = (c - df[f"ema{n}"]) / a * d
    level = np.where(d > 0, df["prior_high"], df["prior_low"])
    f["breakout_strength"] = (c - level) / a * d
    f["range_width"] = (df["prior_high"] - df["prior_low"]) / a
    f["body"] = (c - df["open"]) / a * d
    upper = df["high"] - np.maximum(df["open"], c)
    lower = np.minimum(df["open"], c) - df["low"]
    f["wick_against"] = np.where(d > 0, upper, lower) / a
    for n in (4, 24, 120):
        f[f"ret_{n}"] = (c - c.shift(n)) / a * d
    f["h4_dist"] = df["h4_dist"] * d
    f["h4_slope"] = df["h4_slope"] * d
    f["w_dist"] = df["w_dist"] * d
    f["w_slope"] = df["w_slope"] * d
    utc = df.index.tz_convert("UTC")
    f["hour"] = utc.hour
    f["dow"] = utc.dayofweek
    return f[FEATURES]


def levels(direction: int, entry: float, atr_value: float, symbol: str | None = None) -> dict:
    risk = C.P(symbol, "SL_ATR") * atr_value
    tp = entry + direction * C.P(symbol, "RR") * risk
    return dict(entry=entry, sl=entry - direction * risk, tp1=tp, tp2=tp, risk_dist=risk)


def trend_label(row) -> str:
    name = {1: "bull", -1: "bear", 0: "flat"}
    return f"W={name[int(row['w_bias'])]} 4H={name[int(row['h4_bias'])]}"