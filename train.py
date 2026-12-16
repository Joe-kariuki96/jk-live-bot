"""
Train and test the ML model.  Run this first, then whenever you want to retrain.

    python train.py              # fresh Yahoo download (~2 years of H1), train, test, save model
    python train.py --cached     # reuse data_cache/ (faster while experimenting)

Prints:
  - Baseline: every Trend Breakout setup, no ML              (out-of-sample period)
  - With ML : only setups with ML prob >= threshold           (out-of-sample, live-like: 1 trade per symbol at a time)
  - Precision at different thresholds, so you can pick ML_THRESHOLD in config.py
"Precision" = win rate (trades closing in profit, R > 0). What decides profit is Avg R and profit factor.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from jk_bot import config as C
from jk_bot.data import get_d1, get_h1
from jk_bot.ml import build_dataset, simulate, stats, train_final, walk_forward

CACHE = "data_cache"


def load_symbol(sym: str, cached: bool):
    os.makedirs(CACHE, exist_ok=True)
    f1, fd = f"{CACHE}/{sym}_h1.csv", f"{CACHE}/{sym}_d1.csv"
    if not cached or not (os.path.exists(f1) and os.path.exists(fd)):
        tk = C.SYMBOLS[sym]["yf"]
        print(f"  downloading {sym} ({tk}) ...")
        get_h1(tk, period=C.TRAIN_PERIOD_H1).to_csv(f1)
        get_d1(tk, period=C.TRAIN_PERIOD_D1).to_csv(fd)
    h1 = pd.read_csv(f1, index_col=0, parse_dates=True)
    h1.index = pd.to_datetime(h1.index, utc=True)
    d1 = pd.read_csv(fd, index_col=0, parse_dates=True)
    return h1, d1


def run_training(cached: bool = False, data: dict | None = None, verbose: bool = True) -> dict:
    say = print if verbose else (lambda *a, **k: None)
    parts = []
    for sym in C.SYMBOLS:
        h1, d1 = data[sym] if data else load_symbol(sym, cached)
        ds = build_dataset(sym, h1, d1)
        say(f"  {sym}: {len(ds)} setups (no ML): win {ds['win'].mean() * 100:.1f}%, "
            f"TP hit {ds['tp_hit'].mean() * 100:.1f}%, avg R {ds['R'].mean():+.3f}")
        parts.append(ds)
    ds = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)

    say("\nWalk-forward test (train on past -> predict next block) ...")
    ds["oos_prob"] = walk_forward(ds)
    oos = ds[ds["oos_prob"].notna()]
    thr = C.ML_THRESHOLD

    base = simulate(oos, pd.Series(True, index=oos.index))
    ml = simulate(oos, oos["oos_prob"] >= thr)
    table = pd.DataFrame({"Baseline (no ML)": stats(base), f"With ML (prob >= {thr})": stats(ml)})
    for sym in C.SYMBOLS:
        sub = ml[ml["symbol"] == sym] if not ml.empty else ml
        table[f"{sym} with ML"] = pd.Series(stats(sub))
    say(f"\nOut-of-sample period: {oos['time'].min():%Y-%m-%d} -> {oos['time'].max():%Y-%m-%d}")
    say(table.to_string())

    say("\nBy ML threshold (all out-of-sample setups):")
    rows = []
    for t in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        sel = oos[oos["oos_prob"] >= t]
        rows.append({"threshold": t, "setups": len(sel),
                     "win rate %": round(sel["win"].mean() * 100, 1) if len(sel) else np.nan,
                     "TP hit %": round(sel["tp_hit"].mean() * 100, 1) if len(sel) else np.nan,
                     "avg R": round(sel["R"].mean(), 3) if len(sel) else np.nan})
    say(pd.DataFrame(rows).to_string(index=False))

    sel = oos[oos["oos_prob"] >= thr]
    precision = float(sel["win"].mean()) if len(sel) >= 10 else float("nan")
    bundle = train_final(ds, precision, float(oos["win"].mean()), len(sel))
    say(f"\nModel saved to {C.MODEL_PATH} | OOS precision at {thr}: "
        f"{precision:.2f} on {len(sel)} setups (no-ML base rate {bundle['base_rate']:.2f})")
    if len(sel) and sel["R"].mean() <= 0.05:
        say("WARNING: ML-approved setups did not make money out-of-sample (avg R <= 0.05). Do not trade these signals.")
    os.makedirs("train_results", exist_ok=True)
    ds.to_csv("train_results/setups.csv", index=False)
    table.to_csv("train_results/summary.csv")
    return bundle


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true")
    run_training(cached=ap.parse_args().cached)