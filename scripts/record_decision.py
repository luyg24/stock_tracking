"""Decision ledger: snapshot the current analysis as an actionable recommendation.

Each run appends one row per symbol to ledger/decisions_<date>.csv with the
evidence available at decision time, so post-close backtest can grade it.

Usage:
    python3 scripts/record_decision.py            # snapshot now
    python3 scripts/record_decision.py --note "用户问该买什么"
"""
import argparse
import json
import os
import sys
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_quick import SYMBOLS, analyze, verdict  # noqa: E402

LEDGER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ledger")

# Extra data维度 that improve accuracy (supplementary, computed below):
#   - 距离涨停/跌停空间 (chase risk)
#   - 日内回撤 from day high (momentature deterioration)
#   - 位置: current price vs day range (where in today's range)
def extra_metrics(path: str) -> dict:
    from analyze_quick import load, TODAY
    df = load(path)
    t = df[df["day"].dt.normalize() == TODAY]
    if t.empty:
        return {}
    last = t.iloc[-1]
    day_high, day_low = float(t["high"].max()), float(t["low"].min())
    rng = day_high - day_low
    pos = (float(last["close"]) - day_low) / rng if rng > 0 else None
    # drawdown from day high
    dd = (float(last["close"]) / day_high - 1) * 100 if day_high else None
    # distance to limit up (vs prev close)
    prior = df[df["day"].dt.normalize() < TODAY]
    prev_close = float(prior.iloc[-1]["close"]) if not prior.empty else None
    lim_dist = ((prev_close * 1.1) / float(last["close"]) - 1) * 100 if prev_close else None
    return {
        "day_pos": round(pos, 3) if pos is not None else None,
        "dd_from_high": round(dd, 2) if dd is not None else None,
        "dist_to_limitup": round(lim_dist, 2) if lim_dist is not None else None,
    }


def decide(r: dict) -> tuple[str, str]:
    """Map B-version state to a recommendation. Returns (action, reason)."""
    if "error" in r:
        return "无意见", "数据缺失"
    checks = []
    if not r["breakout"]:
        return "暂不操作", "未突破开盘区间"
    if r["above_vwap"]:
        checks.append("VWAP上方")
    else:
        checks.append("VWAP下方")
    checks.append(f"量能{r['vol_ratio']:.2f}x" if not pd.isna(r["vol_ratio"]) else "量能NaN")
    if not pd.isna(r.get("rel_15m")):
        checks.append(f"15m相对{r['rel_15m']:+.2f}pp")
    all_ok = r["breakout"] and r["above_vwap"] and r["vol_ok"] and r["rel_ok"]
    if all_ok:
        return "买入候选", "；".join(checks)
    # not all confirmed
    if not r["above_vwap"]:
        return "不买/持仓减仓观察", "价格在VWAP下方，日内走弱；" + "；".join(checks)
    return "观察不追", "突破但量价/相对强弱未确认；" + "；".join(checks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    os.makedirs(LEDGER_DIR, exist_ok=True)
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    path = os.path.join(LEDGER_DIR, f"decisions_{date_str}.csv")

    rows = []
    for code, name, csv_path, bp in SYMBOLS:
        try:
            r = analyze(code, name, csv_path, bp)
            if "error" in r:
                row = {"code": code, "name": name, "error": r["error"]}
            else:
                action, reason = decide(r)
                row = {
                    "decision_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                    "bar_time": r["time"],
                    "code": code, "name": name,
                    "price": r["price"], "prev_close": r.get("prev_close"),
                    "day_chg": round(r["day_chg"], 2) if not pd.isna(r["day_chg"]) else None,
                    "vwap": round(r["vwap"], 4) if not pd.isna(r["vwap"]) else None,
                    "dist_vwap": round(r["dist_vwap"], 2) if not pd.isna(r["dist_vwap"]) else None,
                    "vol_ratio": round(r["vol_ratio"], 2) if not pd.isna(r["vol_ratio"]) else None,
                    "rel_15m": round(r["rel_15m"], 2) if not pd.isna(r.get("rel_15m")) else None,
                    "breakout": r["breakout"], "above_vwap": r["above_vwap"],
                    "vol_ok": r["vol_ok"], "rel_ok": r["rel_ok"],
                    "action": action, "reason": reason,
                    "strategy_version": "v0.1-A+B",
                    "note": args.note,
                    **extra_metrics(csv_path),
                }
                print(verdict(r))
                print(f"  → {action} | {reason}\n")
        except Exception as e:  # noqa: BLE001
            row = {"decision_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                   "code": code, "name": name, "error": str(e)}
            print(f"[{code}] ERROR: {e}")
        rows.append(row)

    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    print(f"ledger appended -> {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
