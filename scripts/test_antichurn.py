"""Offline unit test for anti-churn guards (VWAP hysteresis + entry cooldown).

Replays synthetic minute bars through the PURE strategy function — the same
code the live runner uses — and asserts that boundary noise does not spam
signals while genuine moves still alert.

Run: python3 scripts/test_antichurn.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from tracker.strategy import CANDIDATE, WATCH, WEAK, Portfolio, StockState, evaluate

DAY = "2026-12-11"
VWAP_ANCHOR = 10.00


def _mk(day: str, minute: int, close: float, vol: float = 1_000_000) -> dict:
    return {
        "day": pd.Timestamp(f"{day} {minute // 60:02d}:{minute % 60:02d}:00"),
        "open": close, "high": close, "low": close, "close": close,
        "volume": vol, "amount": vol * close,
    }


def daily_df(closes: list[float]) -> pd.DataFrame:
    """过去 N 日日线（不含今日）→ 日线均线层的输入。

    close 恒定 -> MA5 == 该价位，方便推算乖离率 = price/MA5 - 1。
    """
    base = pd.Timestamp(DAY)
    n = len(closes)
    return pd.DataFrame([
        {"day": base - pd.Timedelta(days=n - j), "open": c,
         "high": c * 1.01, "low": c * 0.99, "close": c}
        for j, c in enumerate(closes)
    ])


def build(closes: list[float], start_min: int = 9 * 60 + 30,
          today_vol=1_000_000, prior_vol: float = 500_000
          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Today's bars + 20 prior days at the same clock windows (volume baseline).

    `today_vol` may be a scalar or one value per bar — per-bar values are how
    the 量能方向 (放量/缩量) tests shape the intraday volume profile.
    """
    hist_rows = []
    # prior days define the same-time baseline (default: half of today's volume)
    for d in range(1, 21):
        day = (pd.Timestamp(DAY) - pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        for i, c in enumerate(closes):
            hist_rows.append(_mk(day, start_min + i, VWAP_ANCHOR, vol=prior_vol))
    for i, c in enumerate(closes):
        v = today_vol if np.isscalar(today_vol) else today_vol[i]
        hist_rows.append(_mk(DAY, start_min + i, c, vol=v))
    hist = pd.DataFrame(hist_rows).sort_values("day").reset_index(drop=True)

    # benchmark flat (0% return) so stock's own rise yields positive rel-strength
    bench_rows = []
    for d in range(0, 21):
        day = (pd.Timestamp(DAY) - pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        for i in range(len(closes)):
            bench_rows.append(_mk(day, start_min + i, 100.0))
    bench = pd.DataFrame(bench_rows).sort_values("day").reset_index(drop=True)
    return hist, bench


def replay(closes: list[float], state: StockState | None = None,
           daily: pd.DataFrame | None = None, today_vol=1_000_000) -> list[dict]:
    state = state or StockState(ts_code="test")
    hist, bench = build(closes, today_vol=today_vol)
    signals: list[dict] = []
    prior = hist[hist["day"].dt.normalize() != pd.Timestamp(DAY)]
    today = hist[hist["day"].dt.normalize() == pd.Timestamp(DAY)]
    for i in range(len(closes)):
        # realtime contract: prior days complete, today only received so far
        visible = pd.concat([prior, today[today["day"] <= today.iloc[i]["day"]]],
                            ignore_index=True)
        now = today.iloc[i]["day"]
        state, sigs = evaluate("test", visible, bench, state, Portfolio(), now,
                               daily=daily)
        signals.extend(sigs)
    return signals


def main() -> int:
    fails: list[str] = []

    # 1) price oscillating +/-0.1% around VWAP (inside 0.3% deadband): no flapping
    hover = [VWAP_ANCHOR * (1 + (0.001 if i % 2 == 0 else -0.001)) for i in range(30)]
    sigs = replay(hover)
    if len(sigs) > 1:
        fails.append(f"死区震荡产生 {len(sigs)} 条信号（应 <=1）: {[s['state_to'] for s in sigs]}")
    else:
        print(f"PASS 死区震荡抑制: {len(sigs)} 条信号（无滞回时约 29 条）")

    # 2) a real 2% break below VWAP must still alert exactly once
    weak = [VWAP_ANCHOR * 1.01] * 5 + [VWAP_ANCHOR * 0.98] * 20
    sigs = replay(weak)
    weak_hits = [s for s in sigs if s["state_to"] == WEAK]
    if len(weak_hits) != 1:
        fails.append(f"真实跌破触发 {len(weak_hits)} 次走弱（应恰好 1 次）")
    else:
        print(f"PASS 真实下跌仍提醒: 走弱 {len(weak_hits)} 次")

    # 3) breakout forms a candidate, price then runs past the +2% chase limit and
    #    stays there -> invalidation + cooldown must block repeated re-entry.
    #    NOTE: 09:45 bar IS inside the opening range (open_range_end="09:45"),
    #    so the range must be built from 16 flat bars to lock or_high=10.00.
    #    During the 10-min cooldown every bar would re-trigger if cooldown failed.
    closes = ([10.00] * 16           # 09:30-09:45 opening range locked at 10.00
              + [10.15] * 4          # within limit, above VWAP => candidate
              + [10.25] * 3          # > chase limit 10.20 => invalidate + cooldown
              + [10.15] * 6)         # 09:53-09:58, still in cooldown: must stay quiet
    sigs = replay(closes)
    cands = [s for s in sigs if s["state_to"] == CANDIDATE]
    if len(cands) != 1:
        fails.append(f"候选触发 {len(cands)} 次（应恰好 1 次，冷却期内不重复）: "
                     f"{[s['signal_time'][11:16] for s in cands]}")
    else:
        print(f"PASS 追高冷却防重复: 候选 {len(cands)} 次（无冷却时会反复触发）")

    # 4) 量能方向：缩量(0.2x 基线)单根跌破 VWAP -> 不许转弱
    #    缩量回踩是噪音，放量/持续才是真破位 —— 这是 v0.2 的量能方向防抖
    one_dip = [VWAP_ANCHOR * 1.01] * 12 + [VWAP_ANCHOR * 0.98] + [VWAP_ANCHOR * 1.01] * 8
    sigs = replay(one_dip, today_vol=100_000)     # 基线 500k -> 量能比 0.2x
    weak_hits = [s for s in sigs if s["state_to"] == WEAK]
    if weak_hits:
        fails.append(f"缩量单根跌破触发 {len(weak_hits)} 次走弱（应 0 次）")
    else:
        print("PASS 缩量单根跌破不转弱: 0 次走弱（纯价格防抖时会误报）")

    # 5) 放量单根跌破 -> 立即转弱（量能确认可以替代连续确认）
    surge = [500_000] * 12 + [2_000_000] + [500_000] * 8   # 破位那根量能抬升 4 倍
    sigs = replay(one_dip, today_vol=surge)
    weak_hits = [s for s in sigs if s["state_to"] == WEAK]
    if len(weak_hits) != 1:
        fails.append(f"放量单根跌破触发 {len(weak_hits)} 次走弱（应恰好 1 次）")
    else:
        print("PASS 放量单根跌破即转弱: 走弱 1 次（量能方向确认生效）")

    # 6) 缩量但连续多根跌破 -> 仍必须转弱（不能因为缩量永远沉默）
    sustained = [VWAP_ANCHOR * 1.01] * 12 + [VWAP_ANCHOR * 0.98] * 8
    sigs = replay(sustained, today_vol=100_000)
    weak_hits = [s for s in sigs if s["state_to"] == WEAK]
    if len(weak_hits) != 1:
        fails.append(f"缩量连续跌破触发 {len(weak_hits)} 次走弱（应恰好 1 次）")
    else:
        print("PASS 缩量连续跌破仍转弱: 走弱 1 次（持续确认兜底）")

    # 7) 日线均线层：突破同样成立，但乖离过大 / 站不上 MA5 时必须拦下
    #    16 根 10.00 锁定 or_high=10.00（09:45 含在开盘区间内），现价 10.15
    #    追高上限 10.20 之内
    brk = [10.00] * 16 + [10.15] * 6
    control = [s for s in replay(brk) if s["state_to"] == CANDIDATE]
    if len(control) != 1:
        fails.append(f"日线对照组应触发 1 次候选，实际 {len(control)} 次（用例本身失效）")
    else:
        ok = [s for s in replay(brk, daily=daily_df([10.05] * 20))
              if s["state_to"] == CANDIDATE]        # MA5=10.07, 乖离 +0.8% -> 放行
        far = [s for s in replay(brk, daily=daily_df([9.00] * 20))
               if s["state_to"] == CANDIDATE]       # 乖离约 +10% > 5% -> 拦截
        below = [s for s in replay(brk, daily=daily_df([10.30] * 20))
                 if s["state_to"] == CANDIDATE]     # 现价在 MA5 下方 -> 拦截
        if len(ok) != 1 or far or below:
            fails.append(f"日线门槛异常: 正常{len(ok)}次/乖离过大{len(far)}次/"
                         f"均线下方{len(below)}次（应 1/0/0）")
        else:
            print("PASS 日线均线门槛: 乖离过大与均线下方均拦截，正常放行")

    print()
    if fails:
        print("FAILED:")
        for f in fails:
            print("  -", f)
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
