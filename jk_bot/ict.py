"""
Strategy 2: ICT Kill Zone Reversal (a codable fragment of the Market Maker Models / Model 2022).

SELL setup on M15 (BUY is the mirror image):
  1. Original consolidation = Asian range (19:00-24:00 New York, the evening before)
     Liquidity levels       = Asian high and previous NY day's high (PDH) = buy-side liquidity
  2. Kill zone              = London (02-05 NY) or New York (07-10 NY)
  3. Sweep                  = inside the kill zone price trades ABOVE the Asian high / PDH
                              (it was below the level when the kill zone opened)
  4. Market structure shift = within 3h, a displacement candle (bearish body >= 1 x ATR) CLOSES below
                              the last confirmed swing low that formed before the sweep
  5. Entry                  = SELL LIMIT at the CE (50%) of the newest bearish FVG in that displacement leg
  6. Stop loss              = above the sweep high + 0.1 x ATR
  7. Take profit            = nearest sell-side liquidity (Asian low / PDL) giving >= 2R, capped at 4R
                              (fixed 2R if no liquidity level is far enough)
  8. The limit order is valid 2h; the trade is closed at market after 8h.
Every setup is scored by its own ML model (meta-labelling), trained on years of Dukascopy M15 data.
Only completed candles, confirmed swings and finished sessions are used: no look-ahead.
"""
from __future__ import annotations

import bisect

import numpy as np
import pandas as pd

from . import config as C
from .data import OHLC
from .indicators import atr
from .strategy import h4_trend, weekly_trend
from .trade_manager import new_trade, step

ICT_FEATURES = [
    "direction", "kz", "ny_hour", "dow", "sweep_depth", "swept_both", "swept_asia",
    "disp_body", "fvg_size", "risk_atr", "rr", "asia_width", "bars_to_mss", "pullback_atr",
    "h4_bias", "w_bias", "h4_dist", "w_dist", "atr_pctl", "atr_pct", "ret_16",
    "day_open_pos", "target_liq",
]
KZ_LIST = list(C.ICT_KILLZONES)


# ---------------- preparation ----------------
def prepare(m15: pd.DataFrame, d1: pd.DataFrame) -> pd.DataFrame:
    df = m15[["open", "high", "low", "close"]].copy()
    df["atr"] = atr(df, C.ATR_PERIOD)
    df["atr_pctl"] = df["atr"].rolling(2000, min_periods=200).rank(pct=True)

    ny = df.index.tz_convert(C.ICT_TZ)
    df["ny_hour"] = ny.hour + ny.minute / 60
    df["dow"] = ny.dayofweek
    ny_date = pd.Series(ny.tz_localize(None).normalize(), index=df.index)
    df["ny_date"] = ny_date
    evening = ny.hour >= C.ICT_ASIA_START
    df["sess"] = ny_date + pd.to_timedelta(evening.astype(int), unit="D")

    asia = df[evening]
    df["asia_high"] = df["sess"].map(asia.groupby("sess")["high"].max())
    df["asia_low"] = df["sess"].map(asia.groupby("sess")["low"].min())
    day_hi = df.groupby("ny_date")["high"].max()
    day_lo = df.groupby("ny_date")["low"].min()
    df["pdh"] = df["ny_date"].map(day_hi.shift(1))
    df["pdl"] = df["ny_date"].map(day_lo.shift(1))
    df["day_open"] = df["ny_date"].map(df.groupby("ny_date")["open"].first())

    kz = np.full(len(df), -1)
    for k, (s, e) in enumerate(C.ICT_KILLZONES.values()):
        kz[(df["ny_hour"].values >= s) & (df["ny_hour"].values < e)] = k
    df["kz_id"] = kz

    # higher-time-frame trend (same definitions as Trend Breakout), only completed candles
    h1 = m15.resample("1h").agg(OHLC).dropna()
    h4 = h4_trend(h1).reindex(df.index + pd.Timedelta(minutes=15), method="ffill")
    for col in ("h4_bias", "h4_dist"):
        df[col] = h4[col].values
    day = df.index.tz_convert("UTC").tz_localize(None).normalize()
    wk = weekly_trend(d1).reindex(day - pd.Timedelta(seconds=1), method="ffill")
    for col in ("w_bias", "w_dist"):
        df[col] = wk[col].values
    return df


def _swings(high: np.ndarray, low: np.ndarray, k: int):
    n = len(high)
    sh, sl = [], []
    for i in range(k, n - k):
        if high[i] == high[i - k:i + k + 1].max() and high[i] > high[i - 1]:
            sh.append(i)
        if low[i] == low[i - k:i + k + 1].min() and low[i] < low[i - 1]:
            sl.append(i)
    return sh, sl


def _last_swing_before(swings: list, before: int, confirmed_by: int, k: int):
    """Most recent swing index s < before whose confirmation (s + k) happened by bar confirmed_by."""
    pos = bisect.bisect_left(swings, before) - 1
    while pos >= 0:
        s = swings[pos]
        if s + k <= confirmed_by:
            return s
        pos -= 1
    return None


# ---------------- setup scan ----------------
def scan(df: pd.DataFrame, start_index: int = 0) -> list[dict]:
    """All ICT setups (signal = the MSS candle) found in df. start_index skips older bars for speed."""
    o, h, l, c = (df[x].values for x in ("open", "high", "low", "close"))
    a = df["atr"].values
    k = C.ICT_SWING
    sh, sl = _swings(h, l, k)
    kz = df["kz_id"].values
    dates = df["ny_date"].values
    n = len(df)
    out = []

    # contiguous kill-zone windows (same NY date, same kill zone)
    i = max(start_index, 1)
    windows = []
    while i < n:
        if kz[i] >= 0:
            j = i
            while j + 1 < n and kz[j + 1] == kz[i] and dates[j + 1] == dates[i]:
                j += 1
            windows.append((i, j))
            i = j + 1
        else:
            i += 1

    for i0, i1 in windows:
        r0 = df.iloc[i0]
        if np.isnan(a[i0 - 1]):
            continue
        kz_name = KZ_LIST[int(kz[i0])]
        last_mss = min(i1 + C.ICT_MSS_AFTER_KZ, n - 1)
        for d in (-1, 1):
            if d == -1:
                levels = [("Asia high", r0["asia_high"]), ("PDH", r0["pdh"])]
                levels = [(nm, lv) for nm, lv in levels if np.isfinite(lv) and c[i0 - 1] < lv]
            else:
                levels = [("Asia low", r0["asia_low"]), ("PDL", r0["pdl"])]
                levels = [(nm, lv) for nm, lv in levels if np.isfinite(lv) and c[i0 - 1] > lv]
            if not levels:
                continue
            # 1) sweep
            j, swept = None, []
            for x in range(i0, i1 + 1):
                swept = [nm for nm, lv in levels if (h[x] > lv if d == -1 else l[x] < lv)]
                if swept:
                    j = x
                    break
            if j is None:
                continue
            level = min(lv for nm, lv in levels if nm in swept) if d == -1 else \
                max(lv for nm, lv in levels if nm in swept)
            # 2) market structure shift with displacement
            m, ref = None, None
            for x in range(j, min(j + C.ICT_MSS_WINDOW, last_mss) + 1):
                body = (o[x] - c[x]) if d == -1 else (c[x] - o[x])
                if np.isnan(a[x]) or body < C.ICT_DISP_ATR * a[x]:
                    continue
                if d == -1:
                    s = _last_swing_before(sl, j, x, k)
                    if s is not None and c[x] < l[s]:
                        m, ref = x, s
                        break
                else:
                    s = _last_swing_before(sh, j, x, k)
                    if s is not None and c[x] > h[s]:
                        m, ref = x, s
                        break
            if m is None:
                continue
            ext = h[j:m + 1].max() if d == -1 else l[j:m + 1].min()
            # 3) newest FVG in the displacement leg
            fvg = None
            for x in range(m, j + 1, -1):
                if d == -1 and l[x - 2] > h[x] and l[x - 2] <= ext:
                    fvg = (l[x - 2], h[x])          # (top, bottom) of the bearish gap
                    break
                if d == 1 and h[x - 2] < l[x] and h[x - 2] >= ext:
                    fvg = (l[x], h[x - 2])          # (top, bottom) of the bullish gap
                    break
            if fvg is None:
                continue
            top, bottom = fvg
            entry = (top + bottom) / 2
            if (d == -1 and entry <= c[m]) or (d == 1 and entry >= c[m]):
                continue
            stop = ext - d * C.ICT_SL_BUFFER_ATR * a[m]
            risk = abs(stop - entry)
            if not (C.ICT_MIN_RISK_ATR * a[m] <= risk <= C.ICT_MAX_RISK_ATR * a[m]):
                continue
            # 4) target = opposite liquidity
            if d == -1:
                cands = [("Asia low", r0["asia_low"]), ("PDL", r0["pdl"])]
            else:
                cands = [("Asia high", r0["asia_high"]), ("PDH", r0["pdh"])]
            cands = sorted([(nm, d * (lv - entry) / risk) for nm, lv in cands if np.isfinite(lv)],
                           key=lambda z: z[1])
            pick = next(((nm, rr) for nm, rr in cands if rr >= C.ICT_MIN_RR), None)
            target, rr = (pick if pick else (f"{C.ICT_MIN_RR:g}R", C.ICT_MIN_RR))
            if rr > C.ICT_MAX_RR:
                target, rr = f"{target} (capped {C.ICT_MAX_RR:g}R)", C.ICT_MAX_RR
            tp = entry + d * rr * risk
            body = abs(c[m] - o[m])
            feats = {
                "direction": d, "kz": int(kz[i0]), "ny_hour": df["ny_hour"].iat[m], "dow": df["dow"].iat[m],
                "sweep_depth": abs(ext - level) / a[m], "swept_both": int(len(swept) > 1),
                "swept_asia": int(any("Asia" in s_ for s_ in swept)), "disp_body": body / a[m],
                "fvg_size": (top - bottom) / a[m], "risk_atr": risk / a[m], "rr": rr,
                "asia_width": (r0["asia_high"] - r0["asia_low"]) / a[m], "bars_to_mss": m - j,
                "pullback_atr": abs(entry - c[m]) / a[m],
                "h4_bias": df["h4_bias"].iat[m] * d, "w_bias": df["w_bias"].iat[m] * d,
                "h4_dist": df["h4_dist"].iat[m] * d, "w_dist": df["w_dist"].iat[m] * d,
                "atr_pctl": df["atr_pctl"].iat[m], "atr_pct": a[m] / c[m],
                "ret_16": (c[m] - c[m - 16]) / a[m] * d if m >= 16 else np.nan,
                "day_open_pos": (c[m] - df["day_open"].iat[m]) / a[m] * d,
                "target_liq": int(pick is not None),
            }
            out.append(dict(i=m, sweep_i=j, direction=d, entry=entry, sl=stop, tp=tp, risk=risk, rr=rr,
                            kz=kz_name, swept=" + ".join(swept), target=target, features=feats))
    return out


def to_signal(sym: str, df: pd.DataFrame, s: dict) -> dict:
    return dict(symbol=sym, model="ICT", direction=s["direction"], time=df.index[s["i"]].isoformat(),
                entry=s["entry"], sl=s["sl"], tp1=s["tp"], tp2=s["tp"], risk_dist=s["risk"], tp_r=s["rr"],
                order="limit", fill_bars=C.ICT_FILL_BARS, max_bars=C.ICT_MAX_HOLD_BARS, tf="15m",
                kz=s["kz"], swept=s["swept"], target=s["target"])


# ---------------- training dataset ----------------
def build_dataset(sym: str, m15: pd.DataFrame, d1: pd.DataFrame) -> pd.DataFrame:
    df = prepare(m15, d1)
    hi, lo, cl = df["high"].values, df["low"].values, df["close"].values
    spread = C.SYMBOLS[sym]["spread"]
    rows = []
    for s in scan(df):
        t = new_trade(to_signal(sym, df, s))
        x, tp_hit = s["i"], 0
        while t["status"] != "closed" and x + 1 < len(df):
            x += 1
            if any(e[0] == "TP2" for e in step(t, hi[x], lo[x], cl[x])):
                tp_hit = 1
        if t["status"] != "closed":
            continue
        R = t["R"] - (spread / t["risk_dist"] if t["filled"] else 0.0)
        rows.append(dict(time=df.index[s["i"]], exit_time=df.index[x], symbol=sym, filled=int(t["filled"]),
                         R=R, win=int(t["filled"] and t["R"] > 0), tp_hit=tp_hit, kz_name=s["kz"], swept=s["swept"],
                         target=s["target"], **s["features"]))
    return pd.DataFrame(rows)


# ---------------- live ----------------
def live_setups(sym: str, m15: pd.DataFrame, d1: pd.DataFrame, now) -> list[tuple[dict, pd.DataFrame]]:
    """Fresh setups whose limit order is still waiting to be filled: [(signal, features_row)]."""
    df = prepare(m15, d1)
    hi, lo, cl = df["high"].values, df["low"].values, df["close"].values
    start = max(len(df) - 4 * 24 * 2, 1)                # only the last ~2 days need scanning
    out = []
    for s in scan(df, start_index=start):
        closed_at = df.index[s["i"]] + pd.Timedelta(minutes=15)
        if now - closed_at > pd.Timedelta(minutes=C.ICT_FRESH_MINUTES):
            continue
        sig = to_signal(sym, df, s)
        t = new_trade(sig)
        for x in range(s["i"] + 1, len(df)):            # candles since the signal: still unfilled?
            step(t, hi[x], lo[x], cl[x])
        if t["status"] != "pending":
            continue
        feats = pd.DataFrame([s["features"]])[ICT_FEATURES]
        if feats.isna().any(axis=1).iloc[0]:
            continue
        out.append((sig, feats))
    return out