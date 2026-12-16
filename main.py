"""
JK LIVE BOT - two strategies, each confirmed by its own ML model, signals to Telegram.

  TB  = Trend Breakout          (H1)  model: models/jk_meta_model.joblib   (python train.py)
  ICT = ICT Kill Zone Reversal  (M15) model: models/ict_meta_model.joblib  (python train_ict.py)

    python main.py            # run forever (local), checks every hour at hh:02 UTC
    python main.py --once     # one check then exit (GitHub Actions / cron-job.org)
    python main.py --status   # open signals + results so far
    python main.py --test     # send a test message

Each check, for every symbol and strategy:
  1. follows the open/pending signal candle by candle -> fill / TP / SL / cancel / expiry updates
  2. if nothing is open for that symbol+strategy, looks for a new setup, scores it with the ML model
     and sends it only if ML prob >= the threshold
The TB model retrains itself every RETRAIN_DAYS days. The ICT model is retrained manually (train_ict.py).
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
from jk_bot.data import get_d1, get_h1, get_m15
from jk_bot.ict import live_setups
from jk_bot.ml import load_bundle, model_age_days, predict
from jk_bot.strategy import compute, features, levels, trend_label
from jk_bot.trade_manager import new_trade, step

FRESH_HOURS = 2   # TB: never send a signal from a candle older than this (e.g. after a weekend)


# ---------------- state ----------------
def load_state() -> dict:
    s = {"open": {}, "last_signal": {}, "history": []}
    if os.path.exists(C.STATE_FILE):
        with open(C.STATE_FILE) as fh:
            s.update(json.load(fh))
    # migrate old keys ("XAUUSD") to "XAUUSD|TB"
    for part in ("open", "last_signal"):
        s[part] = {(k if "|" in k else f"{k}|TB"): v for k, v in s[part].items()}
    return s


def save_state(s: dict) -> None:
    with open(C.STATE_FILE, "w") as fh:
        json.dump(s, fh, indent=2, default=str)


# ---------------- models ----------------
def ensure_tb_model() -> dict:
    bundle = load_bundle(C.MODEL_PATH)
    if bundle is None or model_age_days(bundle) >= C.RETRAIN_DAYS:
        from train import run_training
        print("Training Trend Breakout ML model (this takes a minute) ...")
        bundle = run_training(cached=False, verbose=True)
        prec = bundle["oos_precision"]
        tg.send(f"<b>{C.BOT_NAME}</b>\n🧠 Trend Breakout model retrained on {bundle['n_train']} setups\n"
                f"OOS precision @ {bundle['threshold']}: "
                f"{'n/a' if prec != prec else f'{prec:.2f}'} (no-ML base rate {bundle['base_rate']:.2f})")
    return bundle


def load_models() -> dict:
    models = {}
    if C.STRATEGIES.get("TB"):
        models["TB"] = ensure_tb_model()
    if C.STRATEGIES.get("ICT"):
        b = load_bundle(C.ICT_MODEL_PATH)
        if b is None:
            print("ICT model not found (run train_ict.py on your PC and push models/) - ICT skipped")
        else:
            models["ICT"] = b
    return models


# ---------------- Trend Breakout ----------------
def tb_signal(sym: str, h1: pd.DataFrame, d1: pd.DataFrame, bundle: dict) -> dict | None:
    df = compute(h1, d1, sym)
    if df.empty or df["signal"].iloc[-1] == 0:
        return None
    feats = features(df).iloc[[-1]]
    if feats.isna().any(axis=1).iloc[0]:
        return None
    row = df.iloc[-1]
    prob = predict(bundle, feats)
    if prob < bundle["threshold"]:
        print(f"  {sym} TB: setup found but ML prob {prob:.2f} < {bundle['threshold']} - skipped")
        return None
    d = int(row["signal"])
    sig = dict(symbol=sym, model="TB", direction=d, time=df.index[-1].isoformat(), ml_prob=prob,
               oos_precision=bundle["oos_precision"], trend=trend_label(row), order="market", tf="1h")
    sig.update(levels(d, float(row["close"]), float(row["atr"]), sym))
    return sig


# ---------------- tracking ----------------
def follow(key: str, bars: pd.DataFrame, state: dict) -> None:
    t = state["open"].get(key)
    if not t:
        return
    for ts, bar in bars[bars.index > pd.Timestamp(t["last_bar"])].iterrows():
        for event, price in step(t, bar["high"], bar["low"], bar["close"]):
            tg.send(tg.update_message(t, event, price))
        t["last_bar"] = ts.isoformat()
        if t["status"] == "closed":
            rec = {k: t.get(k) for k in ("symbol", "model", "direction", "time", "entry", "sl", "tp2",
                                         "ml_prob", "R", "filled", "kz")}
            rec["model"] = rec["model"] or "TB"
            rec["filled"] = bool(t.get("filled", True))
            rec["closed"] = ts.isoformat()
            state["history"].append(rec)
            state.setdefault("last_exit", {})[key] = ts.isoformat()
            del state["open"][key]
            return


def send_new(key: str, sig: dict, state: dict) -> None:
    if state["last_signal"].get(key) == sig["time"]:
        return
    tg.send(tg.signal_message(sig))
    state["open"][key] = new_trade(sig)
    state["last_signal"][key] = sig["time"]


def process_symbol(sym: str, data: dict, state: dict, models: dict, now: datetime | None = None) -> None:
    now = now or datetime.now(timezone.utc)
    h1, d1, m15 = data.get("h1"), data.get("d1"), data.get("m15")

    if "TB" in models and h1 is not None:
        key = f"{sym}|TB"
        follow(key, h1, state)
        if key not in state["open"]:
            sig = tb_signal(sym, h1, d1, models["TB"])
            if sig and now - (pd.Timestamp(sig["time"]) + timedelta(hours=1)) <= timedelta(hours=FRESH_HOURS):
                send_new(key, sig, state)

    if "ICT" in models and m15 is not None:
        key = f"{sym}|ICT"
        follow(key, m15, state)
        if key not in state["open"]:
            b = models["ICT"]
            last_exit = state.get("last_exit", {}).get(key)
            for sig, feats in live_setups(sym, m15, d1, pd.Timestamp(now)):
                if last_exit and pd.Timestamp(sig["time"]) < pd.Timestamp(last_exit):
                    continue                     # setup formed while the previous ICT trade was still open
                prob = predict(b, feats)
                if prob < b["threshold"]:
                    print(f"  {sym} ICT: setup found but ML prob {prob:.2f} < {b['threshold']} - skipped")
                    continue
                sig.update(ml_prob=prob, oos_precision=b["oos_precision"])
                # catch up on candles already closed since the signal (normally none)
                send_new(key, sig, state)
                follow(key, m15, state)
                break


def run_once(models: dict) -> None:
    state = load_state()
    for sym, cfg in C.SYMBOLS.items():
        try:
            data = {"d1": get_d1(cfg["yf"])}
            if "TB" in models:
                data["h1"] = get_h1(cfg["yf"])
            if "ICT" in models:
                data["m15"] = get_m15(cfg["yf"])
            process_symbol(sym, data, state, models)
            opened = [k.split("|")[1] for k in state["open"] if k.startswith(sym + "|")]
            print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC  {sym}: ok (open: {', '.join(opened) or 'none'})")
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
    print("Open / pending signals:")
    for key, t in s["open"].items():
        print(f"  [{t.get('model', 'TB')}] {'LONG' if t['direction'] == 1 else 'SHORT'} {t['symbol']} "
              f"{t['status']} @ {t['entry']:.2f}  SL {t['sl']:.2f}  TP {t['tp2']:.2f}  "
              f"ML prob {t.get('ml_prob', float('nan')):.2f}")
    h = pd.DataFrame(s["history"])
    if len(h):
        h["model"] = h.get("model", "TB").fillna("TB") if "model" in h else "TB"
        h["filled"] = h["filled"].fillna(True) if "filled" in h else True
        for m, g in h[h["filled"].astype(bool)].groupby("model"):
            print(f"{C.MODEL_NAMES.get(m, m)}: {len(g)} trades | win {(g.R > 0).mean() * 100:.0f}% | "
                  f"total {g.R.sum():+.1f}R")
    for name, path in (("Trend Breakout", C.MODEL_PATH), ("ICT", C.ICT_MODEL_PATH)):
        b = load_bundle(path)
        if b:
            p = b["oos_precision"]
            print(f"{name} model: trained {b['trained_at'][:16]} | OOS precision "
                  f"{'n/a' if p != p else f'{p:.2f}'} @ {b['threshold']}")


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

    models = load_models()
    if args.once:
        return run_once(models)

    if C.SEND_STARTUP_MESSAGE:
        lines = []
        for m, b in models.items():
            p = b["oos_precision"]
            lines.append(f"{C.MODEL_NAMES[m]}: threshold {b['threshold']} · OOS precision "
                         f"{'n/a' if p != p else f'{p:.2f}'}")
        tg.send(f"<b>{C.BOT_NAME}</b> started 🚀\nWatching: {', '.join(C.SYMBOLS)}\n" + "\n".join(lines))
    run_once(models)
    while True:
        wait = seconds_to_next_run()
        print(f"next check in {wait / 60:.0f} min")
        time.sleep(wait)
        models = load_models()
        run_once(models)


if __name__ == "__main__":
    main()