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


def vol_ratio(hist: pd.DataFrame, now: pd.Timestamp) -> float:
    """Last vol_window_min volume vs median of the SAME clock window over the
    prior vol_baseline_days trading days (PRD §3.2 同时段量能)."""
    w = S["vol_window_min"]
    mod = _mod(hist["day"])
    now_mod = int(now.hour * 60 + now.minute)
    window = hist[(mod > now_mod - w) & (mod <= now_mod)]
    if window.empty:
        return float("nan")
    cur = window[window["day"].dt.normalize() == now.normalize()]["volume"].sum()
    per_day = window.groupby(window["day"].dt.normalize())["volume"].sum()
    prior = per_day[per_day.index != now.normalize()].tail(S["vol_baseline_days"])
    if prior.empty or prior.median() <= 0:
        return float("nan")
    return float(cur / prior.median())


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
