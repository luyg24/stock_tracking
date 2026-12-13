"""Post-close backtest: grade today's decisions in ledger/decisions_<date>.csv.

Grading rules (per PRD §6):
  * 买入候选      -> return from decision price to close (and to next-day open
                     when T+1 exit is evaluated) decides right/wrong
  * 观察不追      -> if price rose after decision, count as "missed but safe"
                     only if it did NOT confirm later; if it fell, "correct"
  * 不买/减仓观察  -> price fell = correct, price rose = wrong (missed)
  * 暂不操作      -> flat, graded on whether a later entry would have worked

Same-day verdict uses close vs decision price; T+1 verdict (added next day)
uses next-day open/close for positions that can only be sold tomorrow.

Usage:
    python3 scripts/backtest_day.py                 # grade date = today
    python3 scripts/backtest_day.py --date 2026-12-10
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_quick import load  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER_DIR = os.path.join(ROOT, "ledger")
CSV_MAP = {
    "588170": "data_raw/sina_sh588170_1min.csv",
    "600371": "data_raw/sina_sh600371_1min.csv",
    "601579": "data_raw/sina_sh601579_1min.csv",
}


def grade(action: str, price: float, close: float, day_pos: float | None) -> tuple[str, float, str]:
    """Returns (verdict, pct, explanation)."""
    pct = (close / price - 1) * 100
    if action == "买入候选":
        if pct > 0.3:
            return "正确 ✅", pct, f"收盘较决策价 +{pct:.2f}%，信号有效"
        if pct < -0.3:
            return "错误 ❌", pct, f"收盘较决策价 {pct:.2f}%，买入即浮亏"
        return "中性 ➖", pct, f"收盘较决策价 {pct:.2f}%，无明显验证"
    if action == "观察不追":
        if pct < -0.3:
            return "正确 ✅", pct, f"未追是对的：随后下跌 {pct:.2f}%"
        if pct > 0.8:
            return "错过 ⚠️", pct, f"未追但上涨 {pct:.2f}%，可复盘为何未确认"
        return "中性 ➖", pct, f"走势平淡 {pct:.2f}%，观望无害"
    if action in ("不买/持仓减仓观察",):
        if pct < -0.3:
            return "正确 ✅", pct, f"回避/减仓后下跌 {pct:.2f}%"
        if pct > 0.8:
            return "错误 ❌", pct, f"看空但上涨 {pct:.2f}%，判断反了"
        return "中性 ➖", pct, f"{pct:.2f}%，无明显验证"
    if action == "暂不操作":
        if abs(pct) < 0.5:
            return "中性 ➖", pct, f"{pct:.2f}%，无操作无损失"
        return "参考 ➡️", pct, f"如按其他信号操作会有 {pct:.2f}% 变化"
    return "无评级", pct, "未知动作"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=pd.Timestamp.now().strftime("%Y-%m-%d"))
    args = ap.parse_args()

    ledger_path = os.path.join(LEDGER_DIR, f"decisions_{args.date}.csv")
    if not os.path.exists(ledger_path):
        print(f"no ledger for {args.date}: {ledger_path}")
        return 1
    df = pd.read_csv(ledger_path)
    if "action" not in df.columns:
        print("ledger has no actionable rows")
        return 1

    results = []
    for _, row in df.iterrows():
        code = str(row["code"])
        csv_path = CSV_MAP.get(code)
        if not csv_path or "error" in row.get("error", "") or pd.isna(row.get("price")):
            results.append({**row.to_dict(), "verdict": "无数据", "pct_to_close": None,
                            "explain": row.get("error", "missing price")})
            continue
        bars = load(os.path.join(ROOT, csv_path))
        day = bars[bars["day"].dt.normalize() == pd.Timestamp(args.date)]
        if day.empty:
            results.append({**row.to_dict(), "verdict": "无数据", "pct_to_close": None,
                            "explain": "当日无行情"})
            continue
        # decision bar -> last close of the day
        dec_bar = pd.Timestamp(str(row["bar_time"]))
        after = day[day["day"] > dec_bar]
        close = float(day.iloc[-1]["close"])
        price = float(row["price"])
        if after.empty:
            # decision was at the very last bar: grade against close anyway
            explain_prefix = "决策即收盘，"
        else:
            explain_prefix = ""
        verdict_s, pct, explain = grade(row["action"], price, close, row.get("day_pos"))
        # where in the day's range did it close?
        results.append({
            **row.to_dict(),
            "close": close,
            "pct_to_close": round(pct, 2),
            "verdict": verdict_s,
            "explain": explain_prefix + explain,
            "t1_pending": "是（明日复评：次日开盘/收盘）",
        })

    out = pd.DataFrame(results)
    out_path = os.path.join(LEDGER_DIR, f"backtest_{args.date}.csv")
    out.to_csv(out_path, index=False)

    # report
    print(f"=== 回测报告 {args.date} ===")
    cols = ["decision_time", "code", "name", "price", "action", "close",
            "pct_to_close", "verdict", "explain"]
    cols = [c for c in cols if c in out.columns]
    for _, r in out.iterrows():
        print(f"\n[{r['decision_time']}] {r['name']}({r['code']}) 决策: {r['action']} @ {r['price']}")
        print(f"  收盘 {r.get('close')} | {r['pct_to_close']}% | {r['verdict']}")
        print(f"  {r['explain']}")
        if r.get("t1_pending"):
            print(f"  T+1: {r['t1_pending']}")
    n = out["verdict"].value_counts()
    print("\n汇总:", dict(n))
    print(f"saved -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
