"""Telegram messages for JK LIVE Bot. Needs JK_TELEGRAM_TOKEN and JK_TELEGRAM_CHAT_ID in .env"""
from __future__ import annotations

import math
import os

import requests

from . import config as C


def send(text: str) -> bool:
    token = os.getenv("JK_TELEGRAM_TOKEN")
    chat = os.getenv("JK_TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("---- [Telegram not configured - message printed instead] ----\n" + text + "\n")
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat, "text": text, "parse_mode": "HTML",
                                "disable_web_page_preview": "true"}, timeout=15)
        if not r.ok:
            print(f"[telegram error] {r.status_code} {r.text}")
        return r.ok
    except requests.RequestException as e:
        print(f"[telegram error] {e}")
        return False


def _fmt(x: float, symbol: str) -> str:
    return f"{x:.{C.SYMBOLS[symbol]['digits']}f}"


def signal_message(s: dict) -> str:
    """
    🟢 LONG XAUUSD                         🔴 SHORT XAUUSD · SELL LIMIT
    Entry: 2650.5000                       Entry: 2650.5000
    SL: 2645.2500                          SL: ...   TP: ...
    TP: 2661.0000                          RR: 2.6 | ML prob: 0.61
    RR: 2.0 | ML prob: 0.68                Model OOS precision: 0.52
    Model OOS precision: 0.61              Confluence: ICT Kill Zone Reversal (NY KZ · Asia high swept
    Confluence: Trend Breakout (...)          · MSS · FVG CE → Asia low) + ML Conf
                                           ⏳ Limit valid 2h - cancel if not filled
    """
    sym = s["symbol"]
    model = s.get("model", "TB")
    head = ("🟢 LONG " if s["direction"] == 1 else "🔴 SHORT ") + sym
    if s.get("order") == "limit":
        head += " · BUY LIMIT" if s["direction"] == 1 else " · SELL LIMIT"
    prec = s.get("oos_precision")
    prec_txt = f"{prec:.2f}" if prec is not None and not math.isnan(prec) else "n/a"
    rr = s.get("tp_r", C.P(sym, "RR"))
    if model == "ICT":
        conf = (f"ICT Kill Zone Reversal ({s['kz']} · {s['swept']} swept · MSS · FVG CE → {s['target']})"
                " + ML Conf")
    else:
        conf = f"Trend Breakout ({s['trend']}) + ML Conf"
    msg = (
        f"<b>{head}</b>\n"
        f"Entry: <code>{_fmt(s['entry'], sym)}</code>\n"
        f"SL: <code>{_fmt(s['sl'], sym)}</code>\n"
        f"TP: <code>{_fmt(s['tp2'], sym)}</code>\n"
        f"RR: <code>{rr:.1f}</code> | ML prob: <code>{s['ml_prob']:.2f}</code>\n"
        f"Model OOS precision: {prec_txt}\n"
        f"Confluence: {conf}"
    )
    if s.get("order") == "limit":
        msg += f"\n⏳ Limit valid {s.get('fill_bars', 8) * 15 // 60}h - cancel if not filled"
    return msg


def update_message(s: dict, event: str, price: float) -> str:
    sym = s["symbol"]
    side = "LONG" if s["direction"] == 1 else "SHORT"
    model = C.MODEL_NAMES.get(s.get("model", "TB"), "")
    rr = s.get("tp_r", C.P(sym, "RR"))
    text = {
        "FILLED": f"📥 Limit filled at <code>{_fmt(price, sym)}</code> - trade is live",
        "NOFILL": "⌛ Limit not filled in time - cancel the order",
        "TP_BEFORE_FILL": "🚫 Price reached TP without filling - cancel the order",
        "TP2": f"✅ TP hit at <code>{_fmt(price, sym)}</code> (+{rr:.1f}R)",
        "TP1": f"✅ TP hit at <code>{_fmt(price, sym)}</code>",
        "SL": f"❌ SL hit at <code>{_fmt(price, sym)}</code> (-1R)",
        "BE": f"➖ Closed at break-even <code>{_fmt(price, sym)}</code>",
        "EXPIRED": f"⌛ Time stop - close at market (<code>{_fmt(price, sym)}</code>)",
    }[event]
    return f"<b>{side} {sym}</b> · {model} update\n{text}"