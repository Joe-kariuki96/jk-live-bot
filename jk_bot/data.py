"""Market data: Yahoo Finance (live) and Dukascopy CSV files (ICT training)."""
from __future__ import annotations

import glob
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import config as C

COLS = ["open", "high", "low", "close"]
OHLC = dict(open="first", high="max", low="min", close="last")


# ---------------- Yahoo Finance ----------------
def _download(ticker: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=False,
                     progress=False, prepost=False)
    if df is None or df.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker} ({interval})")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    df = df[COLS].astype(float).dropna()
    return df[~df.index.duplicated(keep="last")].sort_index()


def _utc(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return df


def get_h1(ticker: str, period: str = C.ENTRY_PERIOD) -> pd.DataFrame:
    return drop_incomplete(_utc(_download(ticker, period, C.ENTRY_INTERVAL)), minutes=60)


def get_m15(ticker: str, period: str = C.ICT_PERIOD) -> pd.DataFrame:
    return drop_incomplete(_utc(_download(ticker, period, C.ICT_INTERVAL)), minutes=15)


def get_d1(ticker: str, period: str = C.BIAS_PERIOD) -> pd.DataFrame:
    df = _download(ticker, period, "1d")
    idx = df.index
    df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return df


def drop_incomplete(df: pd.DataFrame, now: datetime | None = None, minutes: int = 60) -> pd.DataFrame:
    """Yahoo labels candles by their START time; keep only candles that have fully closed."""
    now = now or datetime.now(timezone.utc)
    return df[df.index + timedelta(minutes=minutes) <= now]


# ---------------- Dukascopy (ICT training) ----------------
def load_dukascopy(sym: str, directory: str = C.ICT_DATA_DIR) -> pd.DataFrame:
    """
    Reads the M15 CSV downloaded with:
        npx dukascopy-node -i xauusd -from 2015-01-01 -to 2026-12-15 -t m15 -f csv -dir ict_data
    Accepts dukascopy-node files (timestamp in ms) and Dukascopy website exports ("Gmt time" column).
    """
    duka = C.SYMBOLS[sym]["duka"]
    files = sorted(f for f in glob.glob(os.path.join(directory, "*.csv"))
                   if duka in os.path.basename(f).lower().replace(".", "").replace("_", "").replace("-", ""))
    if not files:
        raise FileNotFoundError(f"No Dukascopy file for {sym} in {directory}/ (expected a name containing '{duka}')")
    parts = []
    for f in files:
        raw = pd.read_csv(f)
        raw.columns = [c.strip().lower() for c in raw.columns]
        tcol = next(c for c in raw.columns if c in ("timestamp", "gmt time", "time", "date", "datetime"))
        t = raw[tcol]
        if pd.api.types.is_numeric_dtype(t):
            big = float(t.abs().max())
            unit = "us" if big > 1e14 else "ms" if big > 1e11 else "s"     # epoch in micro-, milli- or seconds
            idx = pd.to_datetime(t, unit=unit, utc=True)
        else:
            idx = pd.to_datetime(t, utc=True, dayfirst=("gmt time" == tcol), format="mixed")
        df = raw[COLS].astype(float)
        df.index = idx
        parts.append(df)
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df[(df["high"] > df["low"]) | (df["open"] != df["close"])]     # drop flat weekend filler candles
    return df


def daily_from_intraday(df: pd.DataFrame) -> pd.DataFrame:
    d1 = df.resample("1D").agg(OHLC).dropna()
    d1.index = d1.index.tz_localize(None)
    return d1