"""
ML confirmation (meta-labelling, Lopez de Prado).

1. Every Trend Breakout setup in history is labelled: 1 = hit TP before SL, 0 = SL or expired.
2. A gradient-boosting model learns which setups tend to win, from the features in strategy.py.
3. Walk-forward test: train on the past, predict the next block of setups, roll forward.
   A purge gap drops training setups whose outcome was still open when the test block starts.
   "Model OOS precision" = % of out-of-sample setups with ML prob >= threshold that hit TP.
4. A final model is trained on all setups and saved for the live bot.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import config as C
from .strategy import FEATURES, compute, features, levels, trend_label
from .trade_manager import new_trade, step


# ---------------- dataset ----------------
def build_dataset(sym: str, h1: pd.DataFrame, d1: pd.DataFrame) -> pd.DataFrame:
    """One row per setup: features + outcome (R, win, exit_time)."""
    df = compute(h1, d1, sym)
    feats = features(df)
    spread = C.SYMBOLS[sym]["spread"]
    hi, lo, cl = df["high"].values, df["low"].values, df["close"].values
    sig, at = df["signal"].values, df["atr"].values
    idx = df.index
    rows = []
    for i in np.flatnonzero(sig != 0):
        if np.isnan(at[i]) or feats.iloc[i].isna().any():
            continue
        d = int(sig[i])
        t = new_trade(dict(symbol=sym, direction=d, time=idx[i].isoformat(), **levels(d, cl[i], at[i], sym)))
        j = i
        while t["status"] == "open" and j + 1 < len(df):
            j += 1
            step(t, hi[j], lo[j], cl[j])
        if t["status"] == "open":                      # outcome not known yet (end of data)
            continue
        rows.append(dict(time=idx[i], exit_time=idx[j], symbol=sym, entry=cl[i], sl=t["sl"], tp=t["tp2"],
                         R=t["R"] - spread / t["risk_dist"], win=int(t["R"] > 0),
                         trend=trend_label(df.iloc[i]), **feats.iloc[i].to_dict()))
    return pd.DataFrame(rows)


def make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=42)


# ---------------- walk-forward ----------------
def walk_forward(ds: pd.DataFrame) -> pd.Series:
    """Out-of-sample probability for every setup after the initial training block (NaN before)."""
    ds = ds.sort_values("time")
    prob = pd.Series(np.nan, index=ds.index)
    n = len(ds)
    start = int(n * C.TRAIN_START_FRACTION)
    edges = np.linspace(start, n, C.WF_FOLDS + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        test_start = ds["time"].iloc[a]
        train = ds.iloc[:a]
        train = train[train["exit_time"] < test_start]          # purge: outcome known before test
        if len(train) < 50 or train["win"].nunique() < 2:
            continue
        m = make_model().fit(train[FEATURES], train["win"])
        prob.iloc[a:b] = m.predict_proba(ds.iloc[a:b][FEATURES])[:, 1]
    return prob.reindex(ds.index)


def simulate(ds: pd.DataFrame, take: pd.Series) -> pd.DataFrame:
    """Live-like: one open signal per symbol at a time; only rows where take is True."""
    out = []
    for sym, g in ds[take].sort_values("time").groupby("symbol"):
        busy_until = None
        for _, r in g.iterrows():
            if busy_until is not None and r["time"] < busy_until:
                continue
            out.append(r)
            busy_until = r["exit_time"]
    return pd.DataFrame(out)


def stats(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return {"Signals": 0}
    r = tr["R"]
    loss = -r[r < 0].sum()
    eq = r.cumsum()
    return {"Signals": len(r), "Precision (TP hit %)": round(tr["win"].mean() * 100, 1),
            "Avg R": round(r.mean(), 3), "Total R": round(r.sum(), 1),
            "Profit factor": round(r[r > 0].sum() / loss, 2) if loss > 0 else np.nan,
            "Max DD (R)": round((eq - eq.cummax()).min(), 1)}


# ---------------- final model ----------------
def train_final(ds: pd.DataFrame, oos_precision: float, base_rate: float, n_oos: int) -> dict:
    model = make_model().fit(ds[FEATURES], ds["win"])
    bundle = dict(model=model, features=FEATURES, threshold=C.ML_THRESHOLD,
                  oos_precision=oos_precision, base_rate=base_rate, n_oos_signals=n_oos,
                  n_train=len(ds), symbols=sorted(ds["symbol"].unique()),
                  trained_at=datetime.now(timezone.utc).isoformat())
    os.makedirs(os.path.dirname(C.MODEL_PATH) or ".", exist_ok=True)
    joblib.dump(bundle, C.MODEL_PATH)
    return bundle


def load_bundle() -> dict | None:
    return joblib.load(C.MODEL_PATH) if os.path.exists(C.MODEL_PATH) else None


def model_age_days(bundle: dict) -> float:
    t = datetime.fromisoformat(bundle["trained_at"])
    return (datetime.now(timezone.utc) - t).total_seconds() / 86400


def predict(bundle: dict, feats_row: pd.DataFrame) -> float:
    return float(bundle["model"].predict_proba(feats_row[bundle["features"]])[:, 1][0])