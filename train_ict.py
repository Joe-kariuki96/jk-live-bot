"""
Train and test the ICT Kill Zone Reversal model on Dukascopy M15 history.

1) Download the data once (needs Node.js), from the jk_live_bot folder:
       npx dukascopy-node -i xauusd -from 2015-01-01 -to 2026-12-15 -t m15 -f csv -dir ict_data
       npx dukascopy-node -i usa30idxusd -from 2015-01-01 -to 2026-12-15 -t m15 -f csv -dir ict_data
2) Run:
       python train_ict.py

Prints the out-of-sample (walk-forward) results with and without ML, the fill rate of the limit orders,
precision by threshold, and saves models/ict_meta_model.joblib (used by main.py).
Retrain every month or two after downloading fresh data (the live bot cannot retrain ICT by itself,
because GitHub does not have the Dukascopy files).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from jk_bot import config as C
from jk_bot.data import daily_from_intraday, load_dukascopy
from jk_bot.ict import ICT_FEATURES, build_dataset
from jk_bot.ml import make_model, simulate, stats, train_final


def walk_forward_ict(ds: pd.DataFrame) -> pd.Series:
    """Train on FILLED past setups only, predict every later setup (filled or not)."""
    ds = ds.sort_values("time")
    prob = pd.Series(np.nan, index=ds.index)
    n = len(ds)
    edges = np.linspace(int(n * C.TRAIN_START_FRACTION), n, C.WF_FOLDS + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        test_start = ds["time"].iloc[a]
        train = ds.iloc[:a]
        train = train[(train["exit_time"] < test_start) & (train["filled"] == 1)]
        if len(train) < 50 or train["win"].nunique() < 2:
            continue
        m = make_model().fit(train[ICT_FEATURES], train["win"])
        prob.iloc[a:b] = m.predict_proba(ds.iloc[a:b][ICT_FEATURES])[:, 1]
    return prob.reindex(ds.index)


def run_training(data: dict | None = None, verbose: bool = True) -> dict:
    say = print if verbose else (lambda *a, **k: None)
    parts = []
    for sym in C.SYMBOLS:
        if data:
            m15, d1 = data[sym]
        else:
            m15 = load_dukascopy(sym)
            d1 = daily_from_intraday(m15)
            say(f"  {sym}: {len(m15):,} M15 candles {m15.index[0]:%Y-%m-%d} -> {m15.index[-1]:%Y-%m-%d}")
        ds = build_dataset(sym, m15, d1)
        f = ds[ds["filled"] == 1]
        say(f"  {sym}: {len(ds)} setups, {ds['filled'].mean() * 100:.0f}% filled | filled trades (no ML): "
            f"win {f['win'].mean() * 100:.1f}%, TP hit {f['tp_hit'].mean() * 100:.1f}%, avg R {f['R'].mean():+.3f}")
        parts.append(ds)
    ds = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
    ds = ds.dropna(subset=ICT_FEATURES).reset_index(drop=True)

    say("\nWalk-forward test (train on past -> predict next block) ...")
    ds["oos_prob"] = walk_forward_ict(ds)
    oos = ds[ds["oos_prob"].notna()]
    thr = C.ICT_ML_THRESHOLD
    if (ds["filled"] == 1).sum() < 150 or oos.empty:
        say(f"\nNOT ENOUGH DATA: only {(ds['filled'] == 1).sum()} filled setups (need at least ~150 for a "
            "trustworthy walk-forward test). Download a longer history (e.g. -from 2015-01-01) and run again.")
        if (ds["filled"] == 1).sum() < 50 or ds.loc[ds["filled"] == 1, "win"].nunique() < 2:
            raise SystemExit("ICT model NOT saved.")

    def filled_stats(sim: pd.DataFrame) -> dict:
        if sim.empty:
            return {"Setups sent": 0}
        st = stats(sim[sim["filled"] == 1])
        return {"Setups sent": len(sim), "Fill rate %": round(sim["filled"].mean() * 100, 1), **st}

    base = simulate(oos, pd.Series(True, index=oos.index))
    ml = simulate(oos, oos["oos_prob"] >= thr)
    table = pd.DataFrame({"Baseline (no ML)": filled_stats(base), f"With ML (prob >= {thr})": filled_stats(ml)})
    for sym in C.SYMBOLS:
        sub = ml[ml["symbol"] == sym] if not ml.empty else ml
        table[f"{sym} with ML"] = pd.Series(filled_stats(sub))
    if not oos.empty:
        say(f"\nOut-of-sample period: {oos['time'].min():%Y-%m-%d} -> {oos['time'].max():%Y-%m-%d}")
    say("(Signals/Precision/R below count FILLED trades only)")
    say(table.to_string())

    say("\nBy ML threshold (all out-of-sample FILLED setups):")
    rows = []
    of = oos[oos["filled"] == 1]
    for t in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        sel = of[of["oos_prob"] >= t]
        rows.append({"threshold": t, "filled setups": len(sel),
                     "win rate %": round(sel["win"].mean() * 100, 1) if len(sel) else np.nan,
                     "TP hit %": round(sel["tp_hit"].mean() * 100, 1) if len(sel) else np.nan,
                     "avg R": round(sel["R"].mean(), 3) if len(sel) else np.nan})
    say(pd.DataFrame(rows).to_string(index=False))

    sel = of[of["oos_prob"] >= thr]
    precision = float(sel["win"].mean()) if len(sel) >= 10 else float("nan")
    filled = ds[ds["filled"] == 1]
    base_rate = float(of["win"].mean()) if len(of) else float("nan")
    bundle = train_final(filled, precision, base_rate, len(sel), feature_cols=ICT_FEATURES,
                         path=C.ICT_MODEL_PATH, threshold=thr, name="ICT")
    say(f"\nModel saved to {C.ICT_MODEL_PATH} | OOS precision (win rate) at {thr}: {precision:.2f} on {len(sel)} "
        f"filled setups (no-ML base rate {bundle['base_rate']:.2f})")
    if len(sel) and sel["R"].mean() <= 0.05:
        say("WARNING: ML-approved ICT setups did not make money out-of-sample (avg R <= 0.05). "
            "Do not trade ICT signals yet - set STRATEGIES['ICT'] = False or keep it on a demo account.")
    os.makedirs("ict_results", exist_ok=True)
    ds.to_csv("ict_results/setups.csv", index=False)
    table.to_csv("ict_results/summary.csv")
    return bundle


if __name__ == "__main__":
    run_training()