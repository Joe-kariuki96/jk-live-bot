"""
Trade management rules, shared by the live tracker and the backtest so both behave the same.

USE_PARTIALS = True (default):
  - Before TP1: stop loss -> -1R ; TP1 -> close 50%, stop moves to break-even
  - After TP1 : back to entry -> close rest at 0 (total +0.5*TP1_R) ; TP2 -> close rest
USE_PARTIALS = False:
  - One target: stop loss -> -1R ; TP2 -> +TP2_R. No break-even move.
Always:
  - If SL and TP are inside the same candle, the stop is assumed first (conservative)
  - After MAX_SIGNAL_BARS candles the trade is closed at market
"""
from __future__ import annotations

from . import config as C


def new_trade(sig: dict) -> dict:
    return dict(sig, tp1_hit=False, bars=0, status="open", R=0.0, last_bar=sig["time"])


def _r(t: dict, price: float) -> float:
    return t["direction"] * (price - t["entry"]) / t["risk_dist"]


def step(t: dict, high: float, low: float, close: float) -> list[tuple[str, float]]:
    """Advance an open trade by one closed candle. Returns events [(name, price)]."""
    sym = t.get("symbol")
    tp1_r, tp2_r = C.P(sym, "TP1_R"), C.P(sym, "TP2_R")
    partials = C.P(sym, "USE_PARTIALS")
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
            t.update(status="closed", R=tp2_r)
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
            t.update(status="closed", R=0.5 * tp1_r + 0.5 * tp2_r)
            events.append(("TP2", t["tp2"]))

    if t["status"] == "open" and t["bars"] >= C.MAX_SIGNAL_BARS:
        r_now = _r(t, close)
        t.update(status="closed", R=(0.5 * tp1_r + 0.5 * r_now) if t["tp1_hit"] else r_now)
        events.append(("EXPIRED", close))
    return events