"""Indicator computations — pure functions on bar DataFrames (PRD 铁律 1).

All functions take "bars received so far" and return computed values; no I/O,
no global state. Used identically by the live runner and the replay/backtest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG

S = CFG["strategy"]


def _mod(day: pd.Series) -> pd.Series:
    return day.dt.hour * 60 + day.dt.minute


def opening_range(today: pd.DataFrame) -> tuple[float, float]:
    """High/low of 09:30 .. open_range_end (locked afterwards, PRD §3.3)."""
    hh, mm = map(int, S["open_range_end"].split(":"))
    cutoff = hh * 60 + mm
    opening = today[_mod(today["day"]) <= cutoff]
    if opening.empty:
        return float("nan"), float("nan")
    return float(opening["high"].max()), float(opening["low"].min())


def vwap(today: pd.DataFrame) -> float:
    """Cumulative day VWAP = sum(amount)/sum(volume) with unit guard.

    East Money reports ETF volume in lots(手): implied vwap ~100x price
    means divide by 100; unresolvable mismatch returns NaN (fail loudly).
    """
    vol, amt = today["volume"].sum(), today["amount"].sum()
    if not vol or not amt or np.isnan(vol) or np.isnan(amt):
        return float("nan")
    v = amt / vol
    px = float(today.iloc[-1]["close"])
    if abs(v / px - 100) < 15:
        v /= 100
    elif abs(v / px - 1) > 0.5:
        return float("nan")
    return float(v)


def vol_ratio(hist: pd.DataFrame, now: pd.Timestamp, lag_min: int = 0) -> float:
    """Last vol_window_min volume vs median of the SAME clock window over the
    prior vol_baseline_days trading days (PRD §3.2 同时段量能).

    `lag_min` shifts the window back in clock time (0 = right now), so the
    same normalised function serves both the current level and its trend —
    comparing two windows that are each baseline-corrected cancels the
    intraday U-shape (thick open, thin lunch) that would poison a raw
    minute-over-minute comparison.
    """
    w = S["vol_window_min"]
    mod = _mod(hist["day"])
    now_mod = int(now.hour * 60 + now.minute) - lag_min
    window = hist[(mod > now_mod - w) & (mod <= now_mod)]
    if window.empty:
        return float("nan")
    cur = window[window["day"].dt.normalize() == now.normalize()]["volume"].sum()
    per_day = window.groupby(window["day"].dt.normalize())["volume"].sum()
    prior = per_day[per_day.index != now.normalize()].tail(S["vol_baseline_days"])
    if prior.empty or prior.median() <= 0:
        return float("nan")
    return float(cur / prior.median())


def vol_trend(hist: pd.DataFrame, now: pd.Timestamp) -> float:
    """% change of the same-time volume ratio vs vol_trend_window_min ago.

    Positive = 量能上升(放量), negative = 量能下降(缩量). NaN when either end
    lacks history (e.g. the first minutes of the session).
    """
    a = vol_ratio(hist, now)
    b = vol_ratio(hist, now, lag_min=S["vol_trend_window_min"])
    if np.isnan(a) or np.isnan(b) or b <= 0:
        return float("nan")
    return float((a / b - 1) * 100)


def cum_vol_ratio(hist: pd.DataFrame, now: pd.Timestamp, lag_min: int = 0) -> float:
    """当日累计成交量 ÷ 过去 N 日同一时点累计量的中位数（全天量能节奏）.

    The smooth counterpart of `vol_trend`: a 5-minute spike can look like a
    trend on its own, the cumulative ratio tells whether today is persistently
    running hotter (or colder) than history.
    """
    mod = _mod(hist["day"])
    now_mod = int(now.hour * 60 + now.minute) - lag_min
    norm = hist["day"].dt.normalize()
    mask = mod <= now_mod
    cur = hist[(norm == now.normalize()) & mask]["volume"].sum()
    if np.isnan(cur) or cur <= 0:
        return float("nan")
    prior = hist[(norm != now.normalize()) & mask]
    per_day = prior.groupby(prior["day"].dt.normalize())["volume"].sum() \
                   .tail(S["vol_baseline_days"])
    if per_day.empty or per_day.median() <= 0:
        return float("nan")
    return float(cur / per_day.median())


def range_ratio(hist: pd.DataFrame, now: pd.Timestamp) -> float:
    """近 range_window_min 分钟振幅 ÷ 过去 N 日同钟点窗口振幅中位数.

    Quantifies 「波动是否比平时大」 — a move with range_ratio ≈ 1 is just
    normal noise for that clock window, not a real fluctuation.
    """
    w = S["range_window_min"]
    mod = _mod(hist["day"])
    now_mod = int(now.hour * 60 + now.minute)
    win = hist[(mod > now_mod - w) & (mod <= now_mod)]
    if win.empty:
        return float("nan")
    day = win["day"].dt.normalize()
    cur = win[day == now.normalize()]
    if cur.empty:
        return float("nan")
    amp = float(cur["high"].max() - cur["low"].min())
    hi = win.groupby(day)["high"].max()
    lo = win.groupby(day)["low"].min()
    prior = (hi - lo).drop(index=now.normalize(), errors="ignore").tail(S["vol_baseline_days"])
    if prior.empty or prior.median() <= 0:
        return float("nan")
    return float(amp / prior.median())


def ret_over(today: pd.DataFrame, now: pd.Timestamp, minutes: int) -> float:
    """% close change over the last `minutes` minutes — the price side of 量价."""
    cut = now - pd.Timedelta(minutes=minutes)
    seg = today[(today["day"] > cut) & (today["day"] <= now)]["close"]
    if len(seg) < 2 or seg.iloc[0] == 0:
        return float("nan")
    return float((seg.iloc[-1] / seg.iloc[0] - 1) * 100)


def vol_state(trend: float) -> str:
    """放量 / 缩量 / 平稳 — three bands with a dead zone so ±noise never flips it."""
    if np.isnan(trend):
        return "未知"
    if trend >= S["vol_trend_up_pct"]:
        return "放量"
    if trend <= -S["vol_trend_down_pct"]:
        return "缩量"
    return "平稳"


def pv_tag(ret_pct: float, state: str) -> str:
    """量价四象限: 放量上涨 / 缩量下跌 / 平量横盘 … (量价配合的定性结论)."""
    if np.isnan(ret_pct) or state == "未知":
        return "量价未知"
    flat = S["pv_flat_pct"]
    direction = ("上涨" if ret_pct > flat else "下跌" if ret_pct < -flat else "横盘")
    prefix = {"放量": "放量", "缩量": "缩量"}.get(state, "平量")
    return prefix + direction


def daily_metrics(daily: pd.DataFrame | None, price: float) -> dict:
    """日线均线位置/斜率/乖离/20日位置（纯函数，数据不足 → NaN 由调用方标注）.

    `daily` holds bars strictly before today (see tracker/daily.py); today's
    contribution enters through the live `price`, so MA5 = mean(last 4 closes
    + current price). Slope compares that with yesterday's MA5 — a flat or
    rising MA5 means the short-term trend is not rolling over.
    """
    trend_ma = dict.fromkeys(S["trend_ma_days"], float("nan"))
    out = {"trend_ma": trend_ma, "days": 0, "ma_fast": float("nan"), "ma_slow": float("nan"),
           "slope_pct": float("nan"), "bias_fast": float("nan"),
           "bias_slow": float("nan"), "bull": None, "pos20": float("nan"),
           "recent_high": float("nan"), "recent_low": float("nan"),
           "avg_true_range": float("nan")}
    if daily is None or daily.empty or "close" not in daily.columns or price <= 0:
        return out
    closes = pd.to_numeric(daily["close"], errors="coerce").dropna()
    n = len(closes)
    out["days"] = int(n)
    for window in trend_ma:
        if n >= window:
            trend_ma[window] = float(closes.tail(window).mean())
    fast, slow = int(S["ma_fast"]), int(S["ma_slow"])

    def _ma(window: int) -> tuple[float, float]:
        """(含当前价的均线, 昨日口径的均线)"""
        now_v = float((closes.tail(window - 1).sum() + price) / window)
        prev_v = float(closes.tail(window).mean())
        return now_v, prev_v

    if n >= fast:
        now_v, prev_v = _ma(fast)
        out["ma_fast"] = now_v
        if prev_v > 0:
            out["slope_pct"] = (now_v / prev_v - 1) * 100
        if now_v > 0:
            out["bias_fast"] = (price / now_v - 1) * 100
    if n >= slow:
        now_v, prev_v = _ma(slow)
        out["ma_slow"] = now_v
        if now_v > 0:
            out["bias_slow"] = (price / now_v - 1) * 100
    if not np.isnan(out["ma_fast"]) and not np.isnan(out["ma_slow"]):
        out["bull"] = bool(out["ma_fast"] > out["ma_slow"])   # 多头排列
    if {"high", "low"}.issubset(daily.columns):
        w = int(S["ma_pos_window"])
        hi = pd.to_numeric(daily["high"], errors="coerce").tail(w).max()
        lo = pd.to_numeric(daily["low"], errors="coerce").tail(w).min()
        if not np.isnan(hi) and not np.isnan(lo) and hi > lo:
            out["pos20"] = float((price - lo) / (hi - lo))    # 0=20日最低, 1=20日最高
        prices = daily[["high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
        recent = prices.tail(w)
        if len(recent) == w and np.isfinite(recent[["high", "low"]]).all().all():
            out["recent_high"] = float(recent["high"].max())
            out["recent_low"] = float(recent["low"].min())
        tr_days = S["true_range_days"]
        sample = prices.tail(tr_days + 1)
        if len(sample) == tr_days + 1 and np.isfinite(sample).all().all():
            prev_close = sample["close"].shift()
            true_range = pd.concat([
                sample["high"] - sample["low"],
                (sample["high"] - prev_close).abs(),
                (sample["low"] - prev_close).abs(),
            ], axis=1).max(axis=1)
            out["avg_true_range"] = float(true_range.iloc[1:].mean())
    return out



def rel_strength(today: pd.DataFrame, bench_today: pd.DataFrame,
                 now: pd.Timestamp) -> float:
    """15-min return of symbol minus benchmark, in percentage points."""
    w = S["rel_window_min"]
    cut = now - pd.Timedelta(minutes=w)

    def ret(df: pd.DataFrame) -> float:
        seg = df[(df["day"] > cut) & (df["day"] <= now)]["close"]
        if len(seg) < 2 or seg.iloc[0] == 0:
            return float("nan")
        return (seg.iloc[-1] / seg.iloc[0] - 1) * 100

    a, b = ret(today), ret(bench_today)
    if np.isnan(a) or np.isnan(b):
        return float("nan")
    return float(a - b)


def breakout_confirmed(today: pd.DataFrame, or_high: float, now: pd.Timestamp) -> bool:
    """Last confirm_bars CLOSED bars all close above opening-range high."""
    closed = today[today["day"] <= now].tail(S["confirm_bars"])
    if len(closed) < S["confirm_bars"] or np.isnan(or_high):
        return False
    return bool((closed["close"] > or_high).all())


def is_stale(today: pd.DataFrame, now: pd.Timestamp) -> bool:
    """True when the latest bar is older than stale_bar_minutes (PRD §B.5)."""
    if today.empty:
        return True
    age = (now - today["day"].max()).total_seconds() / 60
    return age > S["stale_bar_minutes"]
