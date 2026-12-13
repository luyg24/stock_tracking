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


def build(closes: list[float], start_min: int = 9 * 60 + 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Today's bars + 20 prior days at the same clock windows (volume baseline)."""
    hist_rows = []
    # prior days: half today's volume so ratio ~2x => vol_ok True
    for d in range(1, 21):
        day = f"2026-11-{10 + d:02d}" if d <= 20 else DAY
        day = (pd.Timestamp(DAY) - pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        for i, c in enumerate(closes):
            hist_rows.append(_mk(day, start_min + i, VWAP_ANCHOR, vol=500_000))
    for i, c in enumerate(closes):
        hist_rows.append(_mk(DAY, start_min + i, c))
    hist = pd.DataFrame(hist_rows).sort_values("day").reset_index(drop=True)

    # benchmark flat (0% return) so stock's own rise yields positive rel-strength
    bench_rows = []
    for d in range(0, 21):
        day = (pd.Timestamp(DAY) - pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        for i in range(len(closes)):
            bench_rows.append(_mk(day, start_min + i, 100.0))
    bench = pd.DataFrame(bench_rows).sort_values("day").reset_index(drop=True)
    return hist, bench


def replay(closes: list[float], state: StockState | None = None) -> list[dict]:
    state = state or StockState(ts_code="test")
    hist, bench = build(closes)
    signals: list[dict] = []
    prior = hist[hist["day"].dt.normalize() != pd.Timestamp(DAY)]
    today = hist[hist["day"].dt.normalize() == pd.Timestamp(DAY)]
    for i in range(len(closes)):
        # realtime contract: prior days complete, today only received so far
        visible = pd.concat([prior, today[today["day"] <= today.iloc[i]["day"]]],
                            ignore_index=True)
        now = today.iloc[i]["day"]
        state, sigs = evaluate("test", visible, bench, state, Portfolio(), now)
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
    #    oscillates around it -> cooldown must block repeated re-entry
    #    opening range (first 15 bars) = 10.00 => chase limit 10.20
    closes = ([10.00] * 15           # opening range locked at 10.00
              + [10.15] * 5           # within limit, above VWAP => candidate
              + [10.30] * 3           # past chase limit => invalidate + cooldown
              + [10.18, 10.25] * 8)   # oscillate around limit during cooldown
    sigs = replay(closes)
    cands = [s for s in sigs if s["state_to"] == CANDIDATE]
    if len(cands) != 1:
        fails.append(f"候选触发 {len(cands)} 次（应恰好 1 次，冷却期内不重复）: "
                     f"{[s['signal_time'][11:16] for s in cands]}")
    else:
        print(f"PASS 追高冷却防重复: 候选 {len(cands)} 次（无冷却时会反复触发）")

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
