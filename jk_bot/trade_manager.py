"""
Trade management, shared by the live tracker and the backtests so both behave the same.

Market orders (Trend Breakout) start "open". Limit orders (ICT) start "pending":
  - pending : filled when price touches the entry -> event FILLED
              cancelled if not filled within fill_bars candles      -> event NOFILL
              cancelled if price reaches TP before filling          -> event TP_BEFORE_FILL
              if the fill candle also touches the SL, SL is assumed (conservative)
  - open    : stop loss -> -1R ; take profit -> +tp_r ; both in one candle -> SL assumed
              after max_bars candles in the trade -> closed at market (EXPIRED)
USE_PARTIALS = True keeps the old TP1 / break-even / TP2 behaviour for market orders.
"""
from __future__ import annotations

from . import config as C


def new_trade(sig: dict) -> dict:
    d = sig["direction"]
    t = dict(sig, tp1_hit=False, bars=0, status="open", R=0.0, last_bar=sig["time"], filled=True)
    t.setdefault("tp_r", d * (sig["tp2"] - sig["entry"]) / sig["risk_dist"])
    if sig.get("order") == "limit":
        t.update(status="pending", filled=False, wait_bars=0)
    return t


def _r(t: dict, price: float) -> float:
    return t["direction"] * (price - t["entry"]) / t["risk_dist"]


def _step_pending(t: dict, high: float, low: float) -> list[tuple[str, float]]:
    d = t["direction"]
    t["wait_bars"] += 1
    filled = (low <= t["entry"]) if d == 1 else (high >= t["entry"])
    if filled:
        t.update(status="open", filled=True, bars=0)
        events = [("FILLED", t["entry"])]
        if (low <= t["sl"]) if d == 1 else (high >= t["sl"]):
            t.update(status="closed", R=-1.0)
            events.append(("SL", t["sl"]))
        return events
    if (high >= t["tp2"]) if d == 1 else (low <= t["tp2"]):
        t.update(status="closed", R=0.0)
        return [("TP_BEFORE_FILL", t["tp2"])]
    if t["wait_bars"] >= t.get("fill_bars", 8):
        t.update(status="closed", R=0.0)
        return [("NOFILL", t["entry"])]
    return []


def step(t: dict, high: float, low: float, close: float) -> list[tuple[str, float]]:
    """Advance a trade by one closed candle. Returns events [(name, price)]."""
    if t["status"] == "pending":
        return _step_pending(t, high, low)

    sym = t.get("symbol")
    tp1_r = C.P(sym, "TP1_R")
    partials = C.P(sym, "USE_PARTIALS") and t.get("order") != "limit"
    max_bars = t.get("max_bars", C.MAX_SIGNAL_BARS)
    events = []
    d = t["direction"]
    t["bars"] += 1
    hit_sl = (low <= t["sl"]) if d == 1 else (high >= t["sl"])
    hit_tp1 = (high >= t["tp1"]) if d == 1 else (low <= t["tp1"])
    hit_tp2 = (high >= t["tp2"]) if d == 1 else (low <= t["tp2"])

    if not partials:
        if hit_sl:
            t.update(status="closed", R=-1.0)
            events.append(("SL", t["sl"]))
        elif hit_tp2:
            t.update(status="closed", R=t["tp_r"])
            events.append(("TP2", t["tp2"]))
    elif not t["tp1_hit"]:
        if hit_sl:
            t.update(status="closed", R=-1.0)
            events.append(("SL", t["sl"]))
        elif hit_tp1:
            t["tp1_hit"] = True
            t["sl"] = t["entry"]                          # stop to break-even
            events.append(("TP1", t["tp1"]))
    else:
        if hit_sl:                                       # sl == entry now
            t.update(status="closed", R=0.5 * tp1_r)
            events.append(("BE", t["entry"]))
        elif hit_tp2:
            t.update(status="closed", R=0.5 * tp1_r + 0.5 * t["tp_r"])
            events.append(("TP2", t["tp2"]))

    if t["status"] == "open" and t["bars"] >= max_bars:
        r_now = _r(t, close)
        t.update(status="closed", R=(0.5 * tp1_r + 0.5 * r_now) if t["tp1_hit"] else r_now)
        events.append(("EXPIRED", close))
    return events