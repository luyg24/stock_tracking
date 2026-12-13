"""Offline unit tests for the v0.2 pure indicators (PRD 铁律 1: no I/O).

Covers:
  * vol_trend      — 量能升/降 must be baseline-normalised (history's intraday
                     shape cancels out), not a raw minute-over-minute compare
  * cum_vol_ratio  — 全天量能节奏 = today's cumulative vs history's same clock
  * range_ratio    — 波动幅度 vs historical same-window amplitude
  * pv_tag         — 量价四象限 labels
  * daily_metrics  — MA5/MA10 position, slope, bias, 20-day position

Run: python3 scripts/test_indicators.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from tracker import indicators as ind
from tracker.config import CFG

S = CFG["strategy"]
DAY = pd.Timestamp("2026-12-11")
NOW = pd.Timestamp("2026-12-11 10:30:00")
START = 9 * 60 + 30          # 09:30
END = 10 * 60 + 30           # 10:30
CUT = 10 * 60 + 20           # 10:20 — 历史量能在此之后开始萎缩


def _bars(day: pd.Timestamp, vol_fn, close_fn=lambda m: 100.0) -> list[dict]:
    """One day of 1-min bars from 09:30 (`day` is that date's midnight)."""
    rows = []
    for m in range(START, END + 1):
        c = close_fn(m)
        rows.append({
            "day": day + pd.Timedelta(minutes=m),
            "open": c, "high": c, "low": c, "close": c,
            "volume": float(vol_fn(m)), "amount": float(vol_fn(m)) * c,
        })
    return rows


def build_hist(today_vol, prior_vol) -> pd.DataFrame:
    """3 prior days with `prior_vol`(minute) + today with `today_vol`(minute)."""
    rows = []
    for d in (1, 2, 3):
        rows += _bars(DAY - pd.Timedelta(days=d), prior_vol)
    rows += _bars(DAY, today_vol)
    return pd.DataFrame(rows)


def main() -> int:
    fails: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        if cond:
            print(f"PASS {name}")
        else:
            fails.append(f"{name}: {detail}")

    # --- 1) 量能方向：今天与历史同形(只是2倍) -> 趋势必须为 0 ---
    #     历史在 10:20 后萎缩(1M -> 500k)，今天同步萎缩(2M -> 1M)。
    #     原始环比会得出 -50%(假缩量)；同口径校正后应为 0%(平稳)。
    mirror = build_hist(
        today_vol=lambda m: 2_000_000 if m <= CUT else 1_000_000,
        prior_vol=lambda m: 1_000_000 if m <= CUT else 500_000)
    t = ind.vol_trend(mirror, NOW)
    check("量能方向·同形校正(应≈0%)", not np.isnan(t) and abs(t) < 1,
          f"vol_trend={t}（原始环比会误判为 -50%）")
    check("量能方向·同形=平稳", ind.vol_state(t) == "平稳", f"state={ind.vol_state(t)}")

    # --- 2) 量能方向：今天走平而历史在萎缩 -> 相对加速 = 放量 ---
    flat = build_hist(
        today_vol=lambda m: 750_000,
        prior_vol=lambda m: 1_000_000 if m <= CUT else 500_000)
    t2 = ind.vol_trend(flat, NOW)
    check("量能方向·相对加速(应>+25%)", not np.isnan(t2) and t2 >= S["vol_trend_up_pct"],
          f"vol_trend={t2}")
    check("量能方向·加速=放量", ind.vol_state(t2) == "放量", f"state={ind.vol_state(t2)}")

    # --- 3) 量能方向：今天盘中量能衰减(1M→100k)而历史平稳 -> 缩量 ---
    fade = build_hist(today_vol=lambda m: 1_000_000 if m <= CUT else 100_000,
                      prior_vol=lambda m: 500_000)
    t3 = ind.vol_trend(fade, NOW)
    check("量能方向·盘中衰减(应<=-15%)", not np.isnan(t3) and t3 <= -S["vol_trend_down_pct"],
          f"vol_trend={t3}")
    check("量能方向·衰减=缩量", ind.vol_state(t3) == "缩量", f"state={ind.vol_state(t3)}")

    # --- 4) 全天量能节奏：今天每分钟都是历史的 2 倍 -> 累计量比 ≈ 2x，10 分钟前也是 2x ---
    cum = ind.cum_vol_ratio(mirror, NOW)
    cum_lag = ind.cum_vol_ratio(mirror, NOW, lag_min=S["vol_trend_window_min"])
    check("全天节奏=2x", not np.isnan(cum) and abs(cum - 2.0) < 0.05, f"cum={cum}")
    check("全天节奏无变化(Δ≈0)", not np.isnan(cum_lag) and abs(cum - cum_lag) < 0.05,
          f"now={cum} lag={cum_lag}")

    # --- 5) 波动幅度：今天 15 分钟振幅 4，历史同时段振幅 1 -> 4x ---
    rng = build_hist(
        today_vol=lambda m: 500_000,
        prior_vol=lambda m: 500_000)
    # 历史收盘在 100/101 间交替(振幅1)，今天在 100/104 间交替(振幅4)
    mask = rng["day"].dt.normalize() < DAY
    rng.loc[mask, "close"] = [100.0 if i % 2 == 0 else 101.0 for i in range(mask.sum())]
    today_mask = ~mask
    rng.loc[today_mask, "close"] = [100.0 if i % 2 == 0 else 104.0 for i in range(today_mask.sum())]
    rng["high"] = rng["close"]      # bar builder set high=low=100: resync them
    rng["low"] = rng["close"]
    rr = ind.range_ratio(rng, NOW)
    check("波动幅度=4x", not np.isnan(rr) and abs(rr - 4.0) < 0.1, f"range_ratio={rr}")

    # --- 6) 量价四象限标签 ---
    check("量价=放量上涨", ind.pv_tag(0.5, "放量") == "放量上涨", ind.pv_tag(0.5, "放量"))
    check("量价=缩量下跌", ind.pv_tag(-0.5, "缩量") == "缩量下跌", ind.pv_tag(-0.5, "缩量"))
    check("量价=平量横盘", ind.pv_tag(0.0, "平稳") == "平量横盘", ind.pv_tag(0.0, "平稳"))
    check("量价=未知", ind.pv_tag(float("nan"), "放量") == "量价未知", "nan 应为量价未知")

    # --- 7) 日线均线：10 天恒定 10.00，现价 10.50 ---
    d = pd.DataFrame({
        "day": pd.date_range(DAY - pd.Timedelta(days=10), DAY - pd.Timedelta(days=1)),
        "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0,
    })
    dm = ind.daily_metrics(d, 10.50)
    ma_fast, ma_slow = dm["ma_fast"], dm["ma_slow"]
    check("MA5=(4*10+10.5)/5=10.10", abs(ma_fast - 10.10) < 1e-9, f"ma_fast={ma_fast}")
    check("MA10=(9*10+10.5)/10=10.05", abs(ma_slow - 10.05) < 1e-9, f"ma_slow={ma_slow}")
    check("乖离=+3.96%", abs(dm["bias_fast"] - (10.5 / 10.1 - 1) * 100) < 1e-9,
          f"bias={dm['bias_fast']}")
    check("斜率=+1.0%/日", abs(dm["slope_pct"] - 1.0) < 1e-9, f"slope={dm['slope_pct']}")
    check("多头排列=True", dm["bull"] is True, f"bull={dm['bull']}")
    check("20日位置>1(现价高于20日区间)", dm["pos20"] > 1, f"pos20={dm['pos20']}")

    # --- 8) 日线均线：数据缺失 -> 全 NaN 且 days=0（调用方据此标注而非拦截）---
    dm_none = ind.daily_metrics(None, 10.50)
    check("无日线->全NaN", dm_none["days"] == 0 and np.isnan(dm_none["ma_fast"])
          and np.isnan(dm_none["bias_fast"]), f"{dm_none}")
    dm_short = ind.daily_metrics(d.head(6), 10.50)   # 6 天历史：够 MA5 不够 MA10
    check("历史不足->MA10为NaN但MA5可用",
          np.isnan(dm_short["ma_slow"]) and not np.isnan(dm_short["ma_fast"]),
          f"{dm_short}")

    # --- 9) 量能比本体（lag_min 向后平移窗口仍工作）---
    #     `flat`: 今天恒定 750k，历史 10:20 前 1M / 之后 500k
    #     现在窗口 1.5x，10 分钟前窗口 0.75x -> vol_trend = +100%
    vr_now = ind.vol_ratio(flat, NOW)
    vr_lag = ind.vol_ratio(flat, NOW, lag_min=S["vol_trend_window_min"])
    check("vol_ratio 现在=1.5x", abs(vr_now - 1.5) < 0.01, f"vr={vr_now}")
    check("vol_ratio 10分钟前=0.75x", abs(vr_lag - 0.75) < 0.01, f"vr_lag={vr_lag}")

    print()
    if fails:
        print("FAILED:")
        for f in fails:
            print("  - " + f)
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
