"""Score logged live signals against later minute bars and write a daily review."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from .config import CFG, LEDGER_DIR
from .data import load_day
from .ledger import load_signals
from .strategy import CANDIDATE, WEAK

ACTIONABLE = {CANDIDATE: "买入候选", WEAK: "走弱预警"}


def score(signal: dict, bars: pd.DataFrame, day: str, settings: dict) -> dict:
    row = {**signal, "action": ACTIONABLE.get(signal["state_to"], "状态记录")}
    if signal["state_to"] not in ACTIONABLE:
        return {**row, "result": "不计分"}

    code = str(signal["ts_code"]).split(".", 1)[0]
    symbols = {code, f"sh{code}", f"sz{code}"}
    configured = next((s["sina"] for s in CFG["stocks"] if s["code"] == code), None)
    if configured:
        symbols.add(configured)
    if bars.empty:
        return {**row, "result": "缺少行情"}
    session_close = pd.Timestamp(f"{day} 15:00")
    start = pd.Timestamp(signal["signal_time"]) + pd.Timedelta(
        seconds=settings["delay_seconds"])
    after = bars.loc[bars["ts_code"].isin(symbols) &
                     (bars["day"] > start) & (bars["day"] <= session_close)].sort_values("day")
    if after.empty:
        return {**row, "result": "延迟后无行情"}
    if after.iloc[-1]["day"] != session_close:
        return {**row, "result": "缺少收盘分钟线"}

    entry = after.iloc[0]
    price = float(entry["close"])
    close = float(after.iloc[-1]["close"])
    if not (price > 0 and close > 0 and entry["volume"] > 0):
        return {**row, "result": "参考价格或成交量无效"}
    row.update(reference_time=entry["day"], reference_price=price, close=close)
    if entry["day"] == session_close:
        return {**row, "result": "无后续观察窗口"}

    change = (close / price - 1) * 100
    row["close_change_pct"] = change
    if signal["state_to"] == WEAK:
        return {**row, "result": "正确" if change < 0 else "持平" if change == 0 else "错误"}

    minimum, maximum, until = (signal.get(k) for k in ("valid_min", "valid_max", "valid_until"))
    if any(pd.isna(value) for value in (minimum, maximum, until)):
        return {**row, "result": "缺少候选有效窗口"}
    expiry = str(until).strip()
    if len(expiry) <= 8:
        expiry = f"{day} {expiry}"
    try:
        expiry_time = pd.Timestamp(expiry)
    except ValueError:
        return {**row, "result": "候选有效期格式无效"}
    if pd.isna(expiry_time) or expiry_time.tzinfo is not None:
        return {**row, "result": "候选有效期格式无效"}
    if entry["day"] > expiry_time or not float(minimum) <= price <= float(maximum):
        return {**row, "result": "超出候选价格或有效期"}
    cancellations = settings["cancellations"]
    if any(pd.Timestamp(signal["signal_time"]) < t <= entry["day"]
           for t in cancellations.get(signal["ts_code"], [])):
        return {**row, "result": "参考时点前候选已撤销"}

    marked = change - settings["round_trip_cost_bps"] / 100
    return {**row, "marked_pct": marked,
            "result": "正确" if marked > 0 else "持平" if marked == 0 else "错误"}


def review_day(day: str) -> str:
    """Generate a text summary and a CSV from the existing live ledger."""
    date.fromisoformat(day)
    settings = {**CFG["review"]}
    ledger = load_signals(day)
    cancellations: dict = {}
    for s in ledger.to_dict("records"):
        if s["state_from"] == CANDIDATE and s["state_to"] != CANDIDATE:
            cancellations.setdefault(s["ts_code"], []).append(pd.Timestamp(s["signal_time"]))
    settings["cancellations"] = cancellations
    bars = load_day(day)
    rows = [score(s, bars, day, settings) for s in ledger.to_dict("records")]
    details = pd.DataFrame(rows) if rows else ledger.assign(action="", result="")
    path = Path(LEDGER_DIR) / f"review_{day}.csv"
    details.to_csv(path, index=False)

    lines = [
        f"{day} 每日交易提醒复盘",
        f"状态记录 {len(rows)} 条。延迟 {settings['delay_seconds']} 秒后，取下一根有记录的分钟收盘价。",
        f"买入以当日收盘估值并扣 {settings['round_trip_cost_bps']} 基点假设成本。走弱以参考价至收盘的方向评分。",
        "收盘估值不代表可卖或真实成交。成交限制及次日表现需另行核验。",
    ]
    for action in ACTIONABLE.values():
        group = details[details["action"] == action]
        counts = group["result"].value_counts().to_dict()
        correct = counts.get("正确", 0)
        scored = sum(counts.get(key, 0) for key in ("正确", "错误", "持平"))
        outcome = f"{correct}/{scored}（{correct / scored:.1%}）" if scored else "样本不足"
        lines.append(f"{action} {len(group)} 条，准确率 {outcome}。"
                     f"结果分布 {'、'.join(f'{key} {n}' for key, n in counts.items()) or '无'}。")
    lines.append("准确率以可评分信号为分母，持平计入分母。")
    for row in rows:
        if row["action"] != "状态记录":
            move = row.get("marked_pct", row.get("close_change_pct"))
            suffix = f" {move:+.2f}%" if move is not None else ""
            lines.append(f"{row['signal_time'][11:19]} {row['ts_code']} {row['action']} "
                         f"{row['result']}{suffix}")
    if rows:
        lines.append("修正规则时保留原参数作对照。用后续交易日比较，单日结果不自动调参。")
        results = set(details["result"])
        if results & {"缺少行情", "缺少收盘分钟线", "延迟后无行情", "缺少候选有效窗口"}:
            lines.append("先核对行情完整性和信号字段，补齐后重跑。")
        if results & {"超出候选价格或有效期", "参考时点前候选已撤销"}:
            lines.append("回查触发到报价的时差，再比较不同延迟下的可评估比例。")
        for action, suggestion in (
            ("买入候选", "逐条检查失败突破的量能和追价距离，逐项对照简单突破。"),
            ("走弱预警", "检查价格随后收复当日成交均价的预警，比较现有确认根数与更长确认的延迟和误报。"),
        ):
            if ((details["action"] == action) & (details["result"] == "错误")).any():
                lines.append(suggestion)
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="复盘指定交易日的实时信号")
    parser.add_argument("--date", default=date.today().isoformat())
    print(review_day(parser.parse_args().date))
