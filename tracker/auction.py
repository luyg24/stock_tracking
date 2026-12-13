"""Call-auction watch (09:15-09:25): what the opening auction says.

Sina realtime quote works during the auction window: "current" is the
virtual/matched price, volume & amount accumulate. We snapshot every minute,
alert immediately on big gaps / heavy auction volume, and send one
pre-open report at 09:25 when the opening price is fixed.

Plain-language rule (user requirement): say it like a person, not a terminal.
"""
from __future__ import annotations

import os
from datetime import datetime

import requests

from .config import CFG
from .data import load_day, latest_saved_day
from .notify import send_feishu

QUOTE_URL = "https://hq.sinajs.cn/list="


def fetch_snapshot(symbols: list[str], *, timeout: float = 15) -> list[dict]:
    """One realtime quote per symbol (works during auction & session)."""
    r = requests.get(QUOTE_URL + ",".join(symbols),
                     headers={"Referer": "https://finance.sina.com.cn",
                              "User-Agent": "Mozilla/5.0"}, timeout=timeout)
    r.raise_for_status()
    r.encoding = "gbk"
    rows = []
    for line in r.text.strip().splitlines():
        if "=" not in line:
            continue
        sym = line.split("=")[0].split("_")[-1].strip()
        _, separator, payload = line.partition('"')
        if not separator:
            continue
        f = payload.split('"', 1)[0].split(",")
        if len(f) < 32 or not f[0]:
            continue
        rows.append({
            "ts_code": sym, "name": f[0],
            "open": float(f[1] or 0), "prev_close": float(f[2] or 0),
            "current": float(f[3] or 0),
            "volume": float(f[8] or 0),          # matched volume so far (股)
            "amount": float(f[9] or 0),          # matched amount so far (元)
            "date": f[30], "time": f[31],
            "bids": _quote_levels(f[10:20]),
            "asks": _quote_levels(f[20:30]),
        })
    return rows


def _quote_levels(fields: list[str]) -> list[tuple[float, float]]:
    """Sina alternates displayed units and prices, starting at level one."""
    levels = []
    for quantity, price in zip(fields[::2], fields[1::2]):
        try:
            levels.append((float(price or 0), float(quantity or 0)))
        except ValueError:
            levels.append((0.0, 0.0))
    return levels


def _yesterday_amount(hist, sym: str) -> float:
    """昨日全天成交额 — 用来判断竞价是否异常放量。"""
    import pandas as pd
    if hist is None or hist.empty:
        return 0.0
    sub = hist[hist["ts_code"] == sym]
    prior = sub[sub["day"].dt.normalize() < pd.Timestamp.now().normalize()]
    if prior.empty:
        return 0.0
    yday = prior["day"].dt.normalize().max()
    return float(prior[prior["day"].dt.normalize() == yday]["amount"].sum())


def _gap_desc(gap: float) -> str:
    if gap >= 5:
        return "大幅高开"
    if gap >= 2:
        return "明显高开"
    if gap >= 0.5:
        return "小幅高开"
    if gap > -0.5:
        return "基本平开"
    if gap > -2:
        return "小幅低开"
    if gap > -5:
        return "明显低开"
    return "大幅低开"


def _watch_hint(sym: str, label: str, gap: float, amt_ratio: float) -> str:
    hints = []
    if sym == "sh601579" and gap >= 2:
        hints.append("今日高开：盯能否守住昨收价，冲高乏力要小心回落")
    if amt_ratio >= CFG["auction"]["amount_ratio_alert"]:
        hints.append("竞价成交明显放量，多空分歧大，开盘半小时方向很关键")
    if gap <= -2:
        hints.append("低开较多：先看能否收复昨收价，别急着接")
    if not hints:
        hints.append("开盘半小时看方向和量能，有变化随时提醒")
    return "；".join(hints)


def auction_alerts(rows: list[dict], alerted: set) -> list[tuple[str, str]]:
    """Immediate alerts DURING auction (09:15-09:25) on big moves.

    `alerted` is a caller-owned set of keys; each anomaly alerts once per day.
    Returns list of (key, message).
    """
    alerts, cfg_a = [], CFG["auction"]
    hist = load_day(latest_saved_day(datetime.now().date().isoformat()))
    labels = {s["sina"]: s["name"] for s in CFG["stocks"]}
    for row in rows:
        sym = row["ts_code"]
        label = labels.get(sym, sym)
        if sym not in labels or not row["prev_close"] or not row["current"]:
            continue
        gap = (row["current"] / row["prev_close"] - 1) * 100
        y_amt = _yesterday_amount(hist, sym)
        amt_ratio = row["amount"] / y_amt if y_amt else 0
        if abs(gap) >= cfg_a["gap_alert_pct"]:
            key = f"{sym}:gap"
            if key not in alerted:
                alerted.add(key)
                alerts.append((key,
                    f"【竞价异动】{label} {row['time']}\n"
                    f"竞价价 {row['current']:.3f}（较昨收 {gap:+.1f}%，{_gap_desc(gap)}）\n"
                    f"竞价已成交 {row['amount'] / 1e8:.2f} 亿"))
        if amt_ratio >= cfg_a["amount_ratio_alert"]:
            key = f"{sym}:vol"
            if key not in alerted:
                alerted.add(key)
                alerts.append((key,
                    f"【竞价放量】{label} {row['time']}\n"
                    f"竞价成交 {row['amount'] / 1e8:.2f} 亿，已达最近落盘交易日的记录成交额的 {amt_ratio * 100:.1f}%\n"
                    f"多空分歧大，开盘半小时方向很关键"))
    return alerts


def preopen_report(rows: list[dict]) -> None:
    """09:25 opening price fixed → one consolidated pre-open report."""
    date_str = datetime.now().strftime("%Y-%m-%d")
    hist = load_day(latest_saved_day(date_str))
    labels = {s["sina"]: s["name"] for s in CFG["stocks"]}
    cfg_a = CFG["auction"]

    body = ["【竞价情况】"]
    bench = next((r for r in rows if r["ts_code"] == CFG["benchmark"]["sina"]), None)
    for row in rows:
        sym = row["ts_code"]
        if sym not in labels:
            continue
        label = labels[sym]
        if not row["prev_close"] or not row["current"]:
            body.append(f"· {label}：竞价数据异常，开盘后再看")
            continue
        gap = (row["current"] / row["prev_close"] - 1) * 100
        y_amt = _yesterday_amount(hist, sym)
        amt_ratio = row["amount"] / y_amt if y_amt else 0
        vol_note = f"，竞价成交 {row['amount'] / 1e8:.2f} 亿" if row["amount"] else ""
        if y_amt and row["amount"]:
            label_note = "，明显放量" if amt_ratio >= cfg_a["amount_ratio_alert"] else ""
            vol_note += f"（最近落盘交易日的记录成交额的 {amt_ratio * 100:.1f}%{label_note}）"
        body.append(f"· {label}：{_gap_desc(gap)} {gap:+.1f}%（竞价价 {row['current']:.3f}，昨收 {row['prev_close']:.3f}）{vol_note}")
        body.append(f"   ↳ {_watch_hint(sym, label, gap, amt_ratio)}")
    if bench and bench["prev_close"]:
        bgap = (bench["current"] / bench["prev_close"] - 1) * 100
        body.append(f"\n大盘：上证竞价 {bgap:+.1f}%（{_gap_desc(bgap)}）")
    send_feishu(f"【盘前竞价报告】{date_str}", "\n".join(body))


def save_snapshot(rows: list[dict]) -> None:
    """Keep auction snapshots for later review/backtest."""
    import pandas as pd
    date_str = datetime.now().strftime("%Y-%m-%d")
    from .data import BARS_DIR
    path = os.path.join(BARS_DIR, f"auction_{date_str}.csv")
    new = pd.DataFrame(rows)
    new["snap_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if os.path.exists(path):
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)
