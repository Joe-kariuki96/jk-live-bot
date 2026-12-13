"""Yahoo Finance data download (H1 entries + D1 bias)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from . import config as C

COLS = ["open", "high", "low", "close"]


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


def get_h1(ticker: str, period: str = C.ENTRY_PERIOD) -> pd.DataFrame:
    df = _download(ticker, period, C.ENTRY_INTERVAL)
    idx = df.index
    df.index = (idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC"))
    return drop_incomplete(df)


def get_d1(ticker: str, period: str = C.BIAS_PERIOD) -> pd.DataFrame:
    df = _download(ticker, period, "1d")
    idx = df.index
    df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return df


def drop_incomplete(h1: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Yahoo labels H1 candles by their START time; keep only candles that have fully closed."""
    now = now or datetime.now(timezone.utc)
    return h1[h1.index + timedelta(hours=1) <= now]
