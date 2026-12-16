"""
JK LIVE BOT - Streamlit dashboard (Trend Breakout + ICT Kill Zone Reversal).

    streamlit run dashboard.py

Signals are sent by main.py (run by GitHub Actions). This dashboard reads what the bot saved in the repo
(jk_state.json, models/, train_results/, ict_results/) and scans the market live from Yahoo Finance.
It never sends Telegram messages.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from jk_bot import config as C
from jk_bot.data import get_d1, get_h1, get_m15
from jk_bot.ict import ICT_FEATURES, prepare, scan
from jk_bot.ml import load_bundle, model_age_days, predict
from jk_bot.strategy import compute, features, trend_label

st.set_page_config(page_title="JK LIVE BOT", page_icon="📈", layout="wide")


# ---------------- data ----------------
def _cached_csv(sym: str, tf: str):
    f = f"data_cache/{sym}_{tf}.csv"
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True) if tf != "d1" else pd.to_datetime(df.index)
    return df


@st.cache_data(ttl=600, show_spinner=False)
def load_market(sym: str, tf: str):
    """tf: h1 / m15 / d1. Live Yahoo data (cached 10 min); falls back to data_cache/ if Yahoo fails."""
    tk = C.SYMBOLS[sym]["yf"]
    try:
        return {"h1": get_h1, "m15": get_m15, "d1": get_d1}[tf](tk), None
    except Exception as e:
        df = _cached_csv(sym, tf)
        return df, (f"Yahoo unavailable ({e}) - showing cached data" if df is not None else f"Yahoo unavailable: {e}")


def load_state() -> dict:
    s = {"open": {}, "last_signal": {}, "history": []}
    if os.path.exists(C.STATE_FILE):
        with open(C.STATE_FILE) as fh:
            s.update(json.load(fh))
    s["open"] = {(k if "|" in k else f"{k}|TB"): v for k, v in s["open"].items()}
    return s


@st.cache_resource(show_spinner=False)
def get_bundle(path: str, mtime: float):
    return load_bundle(path)


def bundle_for(path: str):
    return get_bundle(path, os.path.getmtime(path)) if os.path.exists(path) else None


def side(d: int) -> str:
    return "🟢 LONG" if d == 1 else "🔴 SHORT"


def fmt(x, sym):
    return f"{x:.{C.SYMBOLS[sym]['digits']}f}" if sym in C.SYMBOLS else f"{x:.2f}"


def prec_txt(b):
    p = b["oos_precision"] if b else float("nan")
    return "n/a" if p != p else f"{p:.2f}"


state = load_state()
tb_b, ict_b = bundle_for(C.MODEL_PATH), bundle_for(C.ICT_MODEL_PATH)
hist = pd.DataFrame(state.get("history", []))
if len(hist):
    hist["model"] = hist["model"].fillna("TB") if "model" in hist else "TB"
    hist["filled"] = hist["filled"].fillna(True).astype(bool) if "filled" in hist else True
trades = hist[hist["filled"]] if len(hist) else hist

# ---------------- header ----------------
st.title("📈 JK LIVE BOT")
st.caption("Two strategies, each confirmed by its own ML model: **Trend Breakout** (H1, Weekly + 4H trend) and "
           "**ICT Kill Zone Reversal** (M15, liquidity sweep + MSS + FVG CE limit). Signals go to Telegram.")

k = st.columns(6)
k[0].metric("Open / pending", len(state.get("open", {})))
k[1].metric("Closed trades", len(trades))
k[2].metric("Win rate", f"{(trades['R'] > 0).mean() * 100:.0f}%" if len(trades) else "-")
k[3].metric("Total R", f"{trades['R'].sum():+.1f}R" if len(trades) else "-")
k[4].metric("TB model OOS precision", prec_txt(tb_b))
k[5].metric("ICT model OOS precision", prec_txt(ict_b) if ict_b else "no model")

tab_live, tab_chart, tab_perf, tab_model = st.tabs(["🔴 Live", "📊 Charts", "💰 Performance", "🧠 Models"])

# ---------------- live ----------------
with tab_live:
    st.subheader("Open and pending signals")
    if state.get("open"):
        rows = []
        for key, t in state["open"].items():
            s = t["symbol"]
            rows.append({"Model": C.MODEL_NAMES.get(t.get("model", "TB")), "Symbol": s, "Side": side(t["direction"]),
                         "Status": "⏳ limit waiting" if t["status"] == "pending" else "✅ in trade",
                         "Entry": fmt(t["entry"], s), "SL": fmt(t["sl"], s), "TP": fmt(t["tp2"], s),
                         "RR": round(t.get("tp_r", C.RR), 1), "ML prob": round(t.get("ml_prob", np.nan), 2),
                         "Signal (UTC)": t["time"][:16].replace("T", " ")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("No open or pending signals right now.")

    if st.button("🔄 Refresh market data"):
        load_market.clear()

    st.subheader("Trend Breakout scan (last closed H1 candle)")
    scan_rows = []
    for sym in C.SYMBOLS:
        h1, w1 = load_market(sym, "h1")
        d1, w2 = load_market(sym, "d1")
        for w in (w1, w2):
            if w:
                st.warning(f"{sym}: {w}")
        if h1 is None or d1 is None or len(h1) < 300:
            continue
        df = compute(h1, d1, sym)
        row = df.iloc[-1]
        sig = int(row["signal"])
        prob = np.nan
        if sig != 0 and tb_b:
            f = features(df).iloc[[-1]]
            if not f.isna().any(axis=1).iloc[0]:
                prob = predict(tb_b, f)
        status = "No setup" if sig == 0 else (f"{side(sig)} setup ✅ ML confirmed" if prob >= C.ML_THRESHOLD
                                              else f"{side(sig)} setup ❌ ML too low")
        scan_rows.append({"Symbol": sym, "Candle (UTC)": f"{df.index[-1]:%Y-%m-%d %H:%M}", "Close": fmt(row["close"], sym),
                          "Trend": trend_label(row), "Breakout above": fmt(row["prior_high"], sym),
                          "Breakout below": fmt(row["prior_low"], sym), "Status": status,
                          "ML prob": None if np.isnan(prob) else round(prob, 2)})
    if scan_rows:
        st.dataframe(pd.DataFrame(scan_rows), hide_index=True, width="stretch")

    st.subheader("ICT setups in the last 3 days (M15)")
    ict_rows = []
    for sym in C.SYMBOLS:
        m15, w = load_market(sym, "m15")
        d1, _ = load_market(sym, "d1")
        if w:
            st.warning(f"{sym} M15: {w}")
        if m15 is None or d1 is None or len(m15) < 500:
            continue
        df = prepare(m15, d1)
        for s in scan(df, start_index=max(len(df) - 4 * 24 * 3, 1)):
            fr = pd.DataFrame([s["features"]])[ICT_FEATURES]
            prob = predict(ict_b, fr) if ict_b and not fr.isna().any(axis=1).iloc[0] else np.nan
            ict_rows.append({"Symbol": sym, "MSS candle (UTC)": f"{df.index[s['i']]:%Y-%m-%d %H:%M}",
                             "Side": side(s["direction"]), "Kill zone": s["kz"], "Swept": s["swept"],
                             "Entry (CE)": fmt(s["entry"], sym), "SL": fmt(s["sl"], sym), "TP": fmt(s["tp"], sym),
                             "Target": s["target"], "RR": round(s["rr"], 1),
                             "ML prob": None if np.isnan(prob) else round(prob, 2),
                             "Sent?": "✅" if prob >= C.ICT_ML_THRESHOLD else "❌ ML too low"})
    if ict_rows:
        st.dataframe(pd.DataFrame(ict_rows).iloc[::-1], hide_index=True, width="stretch")
    else:
        st.info("No ICT setups in the last 3 days.")
    st.caption(f"Page loaded {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC · market data refreshes every 10 minutes · "
               "ICT kill zones: London 02-05 and New York 07-10 (New York time)")

# ---------------- charts ----------------
with tab_chart:
    c1, c2, c3 = st.columns([1, 1, 2])
    sym = c1.selectbox("Symbol", list(C.SYMBOLS))
    view = c2.radio("Chart", ["H1 · Trend Breakout", "M15 · ICT"], horizontal=False)
    bars = c3.slider("Candles to show", 100, 600, 250, step=50)
    d1, _ = load_market(sym, "d1")
    fig = go.Figure()
    if view.startswith("H1"):
        h1, warn = load_market(sym, "h1")
        if h1 is None or d1 is None:
            st.error(warn)
            st.stop()
        df = compute(h1, d1, sym).iloc[-bars:]
        fig.add_trace(go.Candlestick(x=df.index, open=df["open"], high=df["high"], low=df["low"],
                                     close=df["close"], name=sym))
        for col, color in (("ema20", "#f5a623"), ("ema50", "#4a90e2"), ("ema200", "#9b9b9b")):
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col.upper(), line=dict(width=1.2, color=color)))
        fig.add_trace(go.Scatter(x=df.index, y=df["prior_high"], name="Breakout high",
                                 line=dict(width=1, dash="dot", color="#2ecc71")))
        fig.add_trace(go.Scatter(x=df.index, y=df["prior_low"], name="Breakout low",
                                 line=dict(width=1, dash="dot", color="#e74c3c")))
        setups = df[df["signal"] != 0]
        fig.add_trace(go.Scatter(x=setups.index, y=setups["close"], mode="markers", name="TB setup (before ML)",
                                 marker=dict(symbol=np.where(setups["signal"] > 0, "triangle-up", "triangle-down"),
                                             size=9, color=np.where(setups["signal"] > 0, "#2ecc71", "#e74c3c"))))
        model_key = "TB"
    else:
        m15, warn = load_market(sym, "m15")
        if m15 is None or d1 is None:
            st.error(warn)
            st.stop()
        full = prepare(m15, d1)
        df = full.iloc[-bars:]
        fig.add_trace(go.Candlestick(x=df.index, open=df["open"], high=df["high"], low=df["low"],
                                     close=df["close"], name=sym))
        for col, name, color in (("asia_high", "Asia high", "#f5a623"), ("asia_low", "Asia low", "#f5a623"),
                                 ("pdh", "PDH", "#9b59b6"), ("pdl", "PDL", "#9b59b6")):
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=name, line=dict(width=1, dash="dot", color=color)))
        kz = df[df["kz_id"] >= 0]
        fig.add_trace(go.Scatter(x=kz.index, y=kz["low"], mode="markers", name="Kill zone",
                                 marker=dict(symbol="line-ew", size=6, color="rgba(74,144,226,0.6)")))
        sets = [s for s in scan(full, start_index=max(len(full) - bars - 60, 1)) if full.index[s["i"]] >= df.index[0]]
        if sets:
            fig.add_trace(go.Scatter(x=[full.index[s["i"]] for s in sets], y=[s["entry"] for s in sets],
                                     mode="markers", name="ICT setup (FVG CE entry)",
                                     marker=dict(symbol=["triangle-up" if s["direction"] > 0 else "triangle-down" for s in sets],
                                                 size=11, color=["#2ecc71" if s["direction"] > 0 else "#e74c3c" for s in sets],
                                                 line=dict(width=1, color="white"))))
        model_key = "ICT"
    if len(hist):
        sent = hist[(hist["symbol"] == sym) & (hist["model"] == model_key)].copy()
        sent["t"] = pd.to_datetime(sent["time"], utc=True, errors="coerce")
        sent = sent[sent["t"] >= df.index[0]]
        fig.add_trace(go.Scatter(x=sent["t"], y=sent["entry"], mode="markers", name="Signal sent",
                                 marker=dict(symbol="star", size=14, color="gold", line=dict(width=1))))
    t = state.get("open", {}).get(f"{sym}|{model_key}")
    if t:
        for y, name, color in ((t["entry"], "Entry", "white"), (t["sl"], "SL", "#e74c3c"), (t["tp2"], "TP", "#2ecc71")):
            fig.add_hline(y=y, line=dict(color=color, dash="dash", width=1),
                          annotation_text=f"{name} {fmt(y, sym)}", annotation_position="right")
    fig.update_layout(height=620, xaxis_rangeslider_visible=False, template="plotly_dark",
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.04))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    st.plotly_chart(fig, width="stretch")

# ---------------- performance ----------------
with tab_perf:
    if not len(trades):
        st.info("No closed trades yet. Results appear here as signals hit TP or SL.")
    else:
        h = trades.copy()
        h["closed_t"] = pd.to_datetime(h["closed"], utc=True, errors="coerce")
        h = h.sort_values("closed_t")
        eq = go.Figure()
        for m, g in h.groupby("model"):
            eq.add_trace(go.Scatter(x=g["closed_t"], y=g["R"].cumsum(), mode="lines+markers",
                                    name=C.MODEL_NAMES.get(m, m)))
        eq.add_trace(go.Scatter(x=h["closed_t"], y=h["R"].cumsum(), mode="lines", name="Both",
                                line=dict(width=3, color="white")))
        eq.update_layout(height=340, template="plotly_dark", title="Equity curve (in R)",
                         margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(eq, width="stretch")

        per = []
        for (m, s), g in h.groupby(["model", "symbol"]):
            loss = -g["R"][g["R"] < 0].sum()
            per.append({"Model": C.MODEL_NAMES.get(m, m), "Symbol": s, "Trades": len(g),
                        "Win %": round((g["R"] > 0).mean() * 100, 1), "Avg R": round(g["R"].mean(), 2),
                        "Total R": round(g["R"].sum(), 1),
                        "Profit factor": round(g["R"][g["R"] > 0].sum() / loss, 2) if loss > 0 else None})
        st.dataframe(pd.DataFrame(per), hide_index=True, width="stretch")
        if len(hist) > len(trades):
            st.caption(f"{len(hist) - len(trades)} ICT limit orders were cancelled without filling (not counted).")

        show = pd.DataFrame({
            "Model": h["model"].map(lambda m: C.MODEL_NAMES.get(m, m)),
            "Signal (UTC)": h["time"].astype(str).str[:16].str.replace("T", " "),
            "Symbol": h["symbol"], "Side": h["direction"].map(side),
            "Entry": [fmt(x, s) for x, s in zip(h["entry"], h["symbol"])],
            "SL": [fmt(x, s) for x, s in zip(h["sl"], h["symbol"])],
            "TP": [fmt(x, s) for x, s in zip(h["tp2"], h["symbol"])],
            "ML prob": h["ml_prob"].round(2), "Result (R)": h["R"].round(2),
            "Closed (UTC)": h["closed"].astype(str).str[:16].str.replace("T", " ")})
        st.dataframe(show.iloc[::-1], hide_index=True, width="stretch")


# ---------------- models ----------------
def threshold_table(path: str, filled_only: bool):
    if not os.path.exists(path):
        return
    s = pd.read_csv(path)
    if filled_only and "filled" in s:
        s = s[s["filled"] == 1]
    oos = s[s["oos_prob"].notna()]
    if not len(oos):
        return
    rows = []
    for t in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        sel = oos[oos["oos_prob"] >= t]
        rows.append({"Threshold": t, "Trades": len(sel),
                     "Win %": round(sel["win"].mean() * 100, 1) if len(sel) else None,
                     "TP hit %": round(sel["tp_hit"].mean() * 100, 1) if len(sel) and "tp_hit" in sel else None,
                     "Avg R": round(sel["R"].mean(), 3) if len(sel) else None})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


with tab_model:
    for title, b, folder, filled_only, note in (
            ("Trend Breakout model", tb_b, "train_results", False,
             f"Retrains automatically every {C.RETRAIN_DAYS} days on ~2 years of Yahoo H1 data."),
            ("ICT Kill Zone Reversal model", ict_b, "ict_results", True,
             "Trained on Dukascopy M15 history with train_ict.py (retrain manually every 1-2 months).")):
        st.subheader(title)
        if not b:
            st.warning("No model found yet.")
            continue
        c = st.columns(4)
        c[0].metric("Trained", f"{model_age_days(b):.1f} days ago")
        c[1].metric("Trades used", b["n_train"])
        c[2].metric("Threshold", b["threshold"])
        c[3].metric("OOS precision (win rate)", prec_txt(b))
        st.caption(note + " Precision = share of ML-approved out-of-sample trades that closed in profit.")
        if os.path.exists(f"{folder}/summary.csv"):
            st.dataframe(pd.read_csv(f"{folder}/summary.csv", index_col=0), width="stretch")
        threshold_table(f"{folder}/setups.csv", filled_only)