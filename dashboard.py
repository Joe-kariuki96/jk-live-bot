"""
JK LIVE BOT - Streamlit dashboard.

    streamlit run dashboard.py

The signals themselves are sent by main.py (run hourly by GitHub Actions). This dashboard reads what the
bot saved in the repo (jk_state.json, models/, train_results/) and scans the market live from Yahoo Finance.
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
from jk_bot.data import get_d1, get_h1
from jk_bot.ml import load_bundle, model_age_days, predict
from jk_bot.strategy import compute, features, levels, trend_label

st.set_page_config(page_title="JK LIVE BOT", page_icon="📈", layout="wide")


# ---------------- data ----------------
@st.cache_data(ttl=600, show_spinner=False)
def load_market(sym: str):
    """Live Yahoo data (cached 10 min). Falls back to data_cache/ if Yahoo is unreachable."""
    tk = C.SYMBOLS[sym]["yf"]
    try:
        return get_h1(tk), get_d1(tk), None
    except Exception as e:
        f1, fd = f"data_cache/{sym}_h1.csv", f"data_cache/{sym}_d1.csv"
        if os.path.exists(f1) and os.path.exists(fd):
            h1 = pd.read_csv(f1, index_col=0, parse_dates=True)
            h1.index = pd.to_datetime(h1.index, utc=True)
            d1 = pd.read_csv(fd, index_col=0, parse_dates=True)
            return h1, d1, f"Yahoo unavailable ({e}) - showing cached data"
        return None, None, f"Yahoo unavailable: {e}"


def load_state() -> dict:
    if os.path.exists(C.STATE_FILE):
        with open(C.STATE_FILE) as fh:
            return json.load(fh)
    return {"open": {}, "last_signal": {}, "history": []}


@st.cache_resource(show_spinner=False)
def get_bundle(mtime: float):
    return load_bundle()


def side(d: int) -> str:
    return "🟢 LONG" if d == 1 else "🔴 SHORT"


def fmt(x, sym):
    return f"{x:.{C.SYMBOLS[sym]['digits']}f}" if sym in C.SYMBOLS else f"{x:.2f}"


state = load_state()
bundle = get_bundle(os.path.getmtime(C.MODEL_PATH)) if os.path.exists(C.MODEL_PATH) else None
hist = pd.DataFrame(state.get("history", []))

# ---------------- header ----------------
st.title("📈 JK LIVE BOT")
st.caption("Trend Breakout (Weekly + 4H trend, H1 breakout) + ML confirmation · "
           f"RR {C.RR:g} · ML threshold {C.ML_THRESHOLD} · signals go to Telegram every hour")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Open signals", len(state.get("open", {})))
k2.metric("Closed signals", len(hist))
k3.metric("TP hit rate", f"{(hist['R'] > 0).mean() * 100:.0f}%" if len(hist) else "-")
k4.metric("Total R", f"{hist['R'].sum():+.1f}R" if len(hist) else "-")
if bundle:
    p = bundle["oos_precision"]
    k5.metric("Model OOS precision", "n/a" if p != p else f"{p:.2f}",
              help=f"Trained {model_age_days(bundle):.1f} days ago on {bundle['n_train']} setups")
else:
    k5.metric("Model OOS precision", "no model")

tab_live, tab_chart, tab_perf, tab_model = st.tabs(["🔴 Live", "📊 Charts", "💰 Performance", "🧠 Model"])

# ---------------- live ----------------
with tab_live:
    st.subheader("Open signals")
    if state.get("open"):
        rows = [{"Symbol": s, "Side": side(t["direction"]), "Entry": fmt(t["entry"], s), "SL": fmt(t["sl"], s),
                 "TP": fmt(t["tp2"], s), "ML prob": round(t.get("ml_prob", np.nan), 2),
                 "Opened (UTC)": t["time"][:16].replace("T", " "), "Candles held": t.get("bars", 0)}
                for s, t in state["open"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("No open signals right now.")

    st.subheader("Market scan (last closed H1 candle)")
    if st.button("🔄 Refresh market data"):
        load_market.clear()
    scan = []
    for sym in C.SYMBOLS:
        h1, d1, warn = load_market(sym)
        if warn:
            st.warning(f"{sym}: {warn}")
        if h1 is None or len(h1) < 300:
            continue
        df = compute(h1, d1, sym)
        row = df.iloc[-1]
        sig = int(row["signal"])
        prob = np.nan
        if sig != 0 and bundle:
            f = features(df).iloc[[-1]]
            if not f.isna().any(axis=1).iloc[0]:
                prob = predict(bundle, f)
        status = "No setup"
        if sig != 0:
            status = (f"{side(sig)} setup ✅ ML confirmed" if prob >= C.ML_THRESHOLD
                      else f"{side(sig)} setup ❌ ML too low")
        scan.append({"Symbol": sym, "Candle (UTC)": f"{df.index[-1]:%Y-%m-%d %H:%M}",
                     "Close": fmt(row["close"], sym), "Trend": trend_label(row),
                     "Breakout above": fmt(row["prior_high"], sym), "Breakout below": fmt(row["prior_low"], sym),
                     "Status": status, "ML prob": None if np.isnan(prob) else round(prob, 2)})
    if scan:
        st.dataframe(pd.DataFrame(scan), hide_index=True, width="stretch")
    st.caption(f"Page loaded {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Market data refreshes every 10 minutes.")

# ---------------- charts ----------------
with tab_chart:
    sym = st.selectbox("Symbol", list(C.SYMBOLS))
    bars = st.slider("Candles to show (H1)", 100, 600, 250, step=50)
    h1, d1, warn = load_market(sym)
    if h1 is None:
        st.error(warn)
    else:
        df = compute(h1, d1, sym).iloc[-bars:]
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=df.index, open=df["open"], high=df["high"], low=df["low"],
                                     close=df["close"], name=sym))
        for col, color in (("ema20", "#f5a623"), ("ema50", "#4a90e2"), ("ema200", "#9b9b9b")):
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col.upper(), line=dict(width=1.2, color=color)))
        fig.add_trace(go.Scatter(x=df.index, y=df["prior_high"], name="Breakout high",
                                 line=dict(width=1, dash="dot", color="#2ecc71")))
        fig.add_trace(go.Scatter(x=df.index, y=df["prior_low"], name="Breakout low",
                                 line=dict(width=1, dash="dot", color="#e74c3c")))
        setups = df[df["signal"] != 0]
        fig.add_trace(go.Scatter(x=setups.index, y=setups["close"], mode="markers", name="Setup (before ML)",
                                 marker=dict(symbol=np.where(setups["signal"] > 0, "triangle-up", "triangle-down"),
                                             size=9, color=np.where(setups["signal"] > 0, "#2ecc71", "#e74c3c"),
                                             line=dict(width=1, color="white"))))
        if len(hist):
            sent = hist[hist["symbol"] == sym].copy()
            sent["t"] = pd.to_datetime(sent["time"], utc=True)
            sent = sent[sent["t"] >= df.index[0]]
            fig.add_trace(go.Scatter(x=sent["t"], y=sent["entry"], mode="markers", name="Signal sent",
                                     marker=dict(symbol="star", size=14, color="gold", line=dict(width=1))))
        t = state.get("open", {}).get(sym)
        if t:
            for y, name, color in ((t["entry"], "Entry", "white"), (t["sl"], "SL", "#e74c3c"), (t["tp2"], "TP", "#2ecc71")):
                fig.add_hline(y=y, line=dict(color=color, dash="dash", width=1),
                              annotation_text=f"{name} {fmt(y, sym)}", annotation_position="right")
        fig.update_layout(height=620, xaxis_rangeslider_visible=False, template="plotly_dark",
                          margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.04))
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        st.plotly_chart(fig, width="stretch")
        last = df.iloc[-1]
        st.caption(f"Trend now: {trend_label(last)} · ATR(14) {fmt(last['atr'], sym)} · "
                   f"triangles = breakout setups (only those with ML prob ≥ {C.ML_THRESHOLD} are sent) · ★ = signals sent")

# ---------------- performance ----------------
with tab_perf:
    if not len(hist):
        st.info("No closed signals yet. Results appear here as signals hit TP or SL.")
    else:
        h = hist.copy()
        h["closed_t"] = pd.to_datetime(h["closed"], utc=True)
        h = h.sort_values("closed_t")
        h["Cumulative R"] = h["R"].cumsum()
        eq = go.Figure(go.Scatter(x=h["closed_t"], y=h["Cumulative R"], mode="lines+markers",
                                  line=dict(color="#4a90e2", width=2)))
        eq.update_layout(height=320, template="plotly_dark", title="Equity curve (in R)",
                         margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(eq, width="stretch")

        per = []
        for s, g in h.groupby("symbol"):
            loss = -g["R"][g["R"] < 0].sum()
            per.append({"Symbol": s, "Signals": len(g), "TP hit %": round((g["R"] > 0).mean() * 100, 1),
                        "Avg R": round(g["R"].mean(), 2), "Total R": round(g["R"].sum(), 1),
                        "Profit factor": round(g["R"][g["R"] > 0].sum() / loss, 2) if loss > 0 else None})
        st.dataframe(pd.DataFrame(per), hide_index=True, width="stretch")

        show = pd.DataFrame({
            "Opened (UTC)": h["time"].str[:16].str.replace("T", " "),
            "Symbol": h["symbol"], "Side": h["direction"].map(side),
            "Entry": [fmt(x, s) for x, s in zip(h["entry"], h["symbol"])],
            "SL": [fmt(x, s) for x, s in zip(h["sl"], h["symbol"])],
            "TP": [fmt(x, s) for x, s in zip(h["tp2"], h["symbol"])],
            "ML prob": h["ml_prob"].round(2), "Result (R)": h["R"].round(2),
            "Closed (UTC)": h["closed"].str[:16].str.replace("T", " ")})
        st.dataframe(show.iloc[::-1], hide_index=True, width="stretch")

# ---------------- model ----------------
with tab_model:
    if not bundle:
        st.warning("No model found. The bot trains one automatically on its first run (or run `python train.py`).")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Trained", f"{model_age_days(bundle):.1f} days ago")
        c2.metric("Setups used", bundle["n_train"])
        c3.metric("Threshold", bundle["threshold"])
        c4.metric("No-ML base rate", f"{bundle['base_rate']:.2f}")
        st.caption(f"Symbols: {', '.join(bundle['symbols'])} · retrains automatically every {C.RETRAIN_DAYS} days. "
                   f"Break-even precision at RR {C.RR:g} ≈ {1 / (1 + C.RR):.2f} plus spread.")
    if os.path.exists("train_results/summary.csv"):
        st.subheader("Out-of-sample test (walk-forward)")
        st.dataframe(pd.read_csv("train_results/summary.csv", index_col=0), width="stretch")
    if os.path.exists("train_results/setups.csv"):
        s = pd.read_csv("train_results/setups.csv")
        oos = s[s["oos_prob"].notna()]
        if len(oos):
            st.subheader("Precision by ML threshold")
            rows = []
            for t in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
                sel = oos[oos["oos_prob"] >= t]
                rows.append({"Threshold": t, "Setups": len(sel),
                             "Precision %": round(sel["win"].mean() * 100, 1) if len(sel) else None,
                             "Avg R": round(sel["R"].mean(), 3) if len(sel) else None})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")