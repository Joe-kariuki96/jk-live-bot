"""
JK LIVE BOT - Trend Breakout + ML confirmation, signals to Telegram.

    python train.py           # FIRST: train + test the ML model (creates models/jk_meta_model.joblib)
    python main.py            # run forever, checks every hour at hh:02 UTC
    python main.py --once     # one check then exit (Task Scheduler / GitHub Actions)
    python main.py --status   # open signals + results so far
    python main.py --test     # send a test message

Each hourly check, for every symbol:
  1. downloads H1 + D1 candles from Yahoo Finance
  2. follows the open signal (if any) candle by candle -> TP / SL / expiry updates
  3. if no signal is open: checks the last closed H1 candle for a Trend Breakout setup,
     scores it with the ML model and sends it only if ML prob >= ML_THRESHOLD
The model is retrained automatically every RETRAIN_DAYS days.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from datetime import datetime, timedelta, timezone

import pandas as pd
from dotenv import load_dotenv

from jk_bot import config as C
from jk_bot import telegram_bot as tg
from jk_bot.data import get_d1, get_h1
from jk_bot.ml import load_bundle, model_age_days, predict
from jk_bot.strategy import compute, features, levels, trend_label
from jk_bot.trade_manager import new_trade, step

FRESH_HOURS = 2   # never send a signal from a candle older than this (e.g. after a weekend)


# ---------------- state ----------------
def load_state() -> dict:
    if os.path.exists(C.STATE_FILE):
        with open(C.STATE_FILE) as fh:
            return json.load(fh)
    return {"open": {}, "last_signal": {}, "history": []}


def save_state(s: dict) -> None:
    with open(C.STATE_FILE, "w") as fh:
        json.dump(s, fh, indent=2)


# ---------------- model ----------------
def ensure_model(force: bool = False) -> dict:
    bundle = load_bundle()
    if force or bundle is None or model_age_days(bundle) >= C.RETRAIN_DAYS:
        from train import run_training
        print("Training ML model (this takes a minute) ...")
        bundle = run_training(cached=False, verbose=True)
        prec = bundle["oos_precision"]
        tg.send(f"<b>{C.BOT_NAME}</b>\n🧠 Model retrained on {bundle['n_train']} setups\n"
                f"OOS precision @ {bundle['threshold']}: "
                f"{'n/a' if prec != prec else f'{prec:.2f}'} (no-ML base rate {bundle['base_rate']:.2f})")
    return bundle


# ---------------- one symbol ----------------
def check_signal(sym: str, h1: pd.DataFrame, d1: pd.DataFrame, bundle: dict) -> dict | None:
    df = compute(h1, d1, sym)
    if df.empty or df["signal"].iloc[-1] == 0:
        return None
    feats = features(df).iloc[[-1]]
    if feats.isna().any(axis=1).iloc[0]:
        return None
    row = df.iloc[-1]
    prob = predict(bundle, feats)
    if prob < bundle["threshold"]:
        print(f"  {sym}: setup found but ML prob {prob:.2f} < {bundle['threshold']} - skipped")
        return None
    d = int(row["signal"])
    sig = dict(symbol=sym, direction=d, time=df.index[-1].isoformat(), ml_prob=prob,
               oos_precision=bundle["oos_precision"], trend=trend_label(row))
    sig.update(levels(d, float(row["close"]), float(row["atr"]), sym))
    return sig


def process_symbol(sym: str, h1: pd.DataFrame, d1: pd.DataFrame, state: dict, bundle: dict,
                   now: datetime | None = None) -> None:
    now = now or datetime.now(timezone.utc)

    # 1) follow the open signal on this symbol
    t = state["open"].get(sym)
    if t:
        for ts, bar in h1[h1.index > pd.Timestamp(t["last_bar"])].iterrows():
            for event, price in step(t, bar["high"], bar["low"], bar["close"]):
                tg.send(tg.update_message(t, event, price))
            t["last_bar"] = ts.isoformat()
            if t["status"] == "closed":
                state["history"].append({k: t[k] for k in
                                         ("symbol", "direction", "time", "entry", "sl", "tp2", "ml_prob", "R")}
                                        | {"closed": ts.isoformat()})
                del state["open"][sym]
                break

    # 2) look for a new signal
    if sym in state["open"]:
        return
    sig = check_signal(sym, h1, d1, bundle)
    if not sig or state["last_signal"].get(sym) == sig["time"]:
        return
    if now - (pd.Timestamp(sig["time"]) + timedelta(hours=1)) > timedelta(hours=FRESH_HOURS):
        return
    tg.send(tg.signal_message(sig))
    state["open"][sym] = new_trade(sig)
    state["last_signal"][sym] = sig["time"]


def run_once(bundle: dict) -> None:
    state = load_state()
    for sym, cfg in C.SYMBOLS.items():
        try:
            h1 = get_h1(cfg["yf"])
            d1 = get_d1(cfg["yf"])
            process_symbol(sym, h1, d1, state, bundle)
            print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC  {sym}: ok "
                  f"(last candle {h1.index[-1]:%Y-%m-%d %H:%M}, open: {'yes' if sym in state['open'] else 'no'})")
        except Exception as e:                        # one symbol failing must not stop the others
            print(f"{sym}: ERROR {e}")
            traceback.print_exc()
    save_state(state)


def seconds_to_next_run() -> float:
    now = datetime.now(timezone.utc)
    nxt = now.replace(minute=C.RUN_AT_MINUTE, second=0, microsecond=0)
    if nxt <= now:
        nxt += timedelta(hours=1)
    return (nxt - now).total_seconds()


def print_status() -> None:
    s = load_state()
    print("Open signals:")
    for sym, t in s["open"].items():
        print(f"  {'LONG' if t['direction'] == 1 else 'SHORT'} {sym} @ {t['entry']:.2f}  SL {t['sl']:.2f}  "
              f"TP {t['tp2']:.2f}  ML prob {t.get('ml_prob', float('nan')):.2f}")
    h = pd.DataFrame(s["history"])
    if len(h):
        print(f"Closed: {len(h)} | TP hit {(h.R > 0).mean() * 100:.0f}% | total {h.R.sum():+.1f}R")
    b = load_bundle()
    if b:
        print(f"Model: trained {b['trained_at'][:16]} on {b['n_train']} setups | "
              f"OOS precision {b['oos_precision']:.2f} @ {b['threshold']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    load_dotenv()

    if args.status:
        return print_status()
    if args.test:
        ok = tg.send(f"<b>{C.BOT_NAME}</b>\n✅ Test message - Telegram is connected.")
        return print("sent" if ok else "not sent - check JK_TELEGRAM_TOKEN / JK_TELEGRAM_CHAT_ID")

    bundle = ensure_model()
    if args.once:
        return run_once(bundle)

    if C.SEND_STARTUP_MESSAGE:
        p = bundle["oos_precision"]
        tg.send(f"<b>{C.BOT_NAME}</b> started 🚀\nWatching: {', '.join(C.SYMBOLS)} (H1)\n"
                f"Trend Breakout (W + 4H) + ML Conf · RR {C.RR:g} · ML threshold {bundle['threshold']}\n"
                f"Model OOS precision: {'n/a' if p != p else f'{p:.2f}'}")
    run_once(bundle)
    while True:
        wait = seconds_to_next_run()
        print(f"next check in {wait / 60:.0f} min")
        time.sleep(wait)
        bundle = ensure_model()          # retrains automatically when the model is old
        run_once(bundle)


if __name__ == "__main__":
    main()