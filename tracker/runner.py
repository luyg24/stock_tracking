"""Live runner: the once-per-minute decision loop (M1).

Lifecycle per PRD §8:
  09:30-15:00  every minute: fetch -> persist -> evaluate (pure strategy)
               -> append ledger on state change -> email on state change
  15:01        review live signals and send the daily review

Run:  python3 -m tracker.runner            (full day loop)
      python3 -m tracker.runner --once     (single tick, for testing)
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .config import CFG, ROOT
from .daily import load_daily
from .data import fetch_all, load_day, persist, trading_session
from .ledger import append_signals
from .notify import notify_signal, send_feishu
from .strategy import CANDIDATE, PAUSED, Portfolio, StockState, evaluate

STATE_PATH = Path(ROOT) / "ledger" / "live_state.json"


def _load_states() -> dict[str, StockState]:
    states: dict[str, StockState] = {}
    if STATE_PATH.exists():
        import json
        raw = json.loads(STATE_PATH.read_text())
        states = {k: StockState(**v) for k, v in raw.items()}
    # top up any newly-configured symbols (stock pool can grow at any time)
    for s in CFG["stocks"]:
        if s["sina"] not in states:
            states[s["sina"]] = StockState(ts_code=s["sina"])
    return states


def _save_states(states: dict[str, StockState]) -> None:
    import json
    STATE_PATH.write_text(json.dumps(
        {k: v.to_dict() for k, v in states.items()}, ensure_ascii=False, indent=1))


def tick(portfolio: Portfolio, states: dict[str, StockState]) -> list[dict]:
    """One decision round. Returns emitted signals (also persisted+notified)."""
    now = datetime.now()
    bars = fetch_all()
    persist(bars)

    today = now.strftime("%Y-%m-%d")
    hist = load_day(today)              # includes everything received today
    bench = hist[hist["ts_code"] == CFG["benchmark"]["sina"]]
    daily_map = load_daily(pd.Timestamp(now))  # 日线均线层：每日一取，失败自动降级
    signals: list[dict] = []

    for stock in CFG["stocks"]:
        sym = stock["sina"]
        sub = hist[hist["ts_code"] == sym]
        if sub.empty:
            continue
        st = states[sym]
        new_state, sigs = evaluate(sym, sub, bench, st, portfolio,
                                   pd.Timestamp(now), daily=daily_map.get(sym))
        states[sym] = new_state
        for s in sigs:
            s["ts_code"] = f"{stock['code']}.{stock['name']}" if "." not in sym else sym
        signals.extend(sigs)

    if signals:
        from .market_context import add_market_context
        add_market_context(signals)
        append_signals(signals)
        for s in signals:
            notify_signal(s)
        _save_states(states)
    return signals


def print_board(states: dict[str, StockState]) -> None:
    now = datetime.now().strftime("%H:%M:%S")
    print(f"\n--- 面板 {now} ---")
    for sym, st in states.items():
        mark = "🔴" if st.status == CANDIDATE else ("⏸" if st.status == PAUSED else "  ")
        print(f"{mark} {sym}: {st.status}  {st.last_reason[:70]}")


def run_backtest_hook() -> None:
    """Write the daily review and deliver it through the configured channels."""
    from .notify import send, send_feishu
    from .review import review_day

    today = datetime.now().strftime("%Y-%m-%d")
    marker = Path(ROOT) / "ledger" / f"review_sent_{today}.txt"
    if marker.exists():
        return
    report = review_day(today)
    subject = f"【每日复盘】{today}"
    if send_feishu(subject, report) or send(subject, report):
        marker.write_text("sent")
    print(report)


def _in_auction(now: datetime) -> bool:
    """09:15–09:25 call-auction window on trading days (config-driven).

    Window extends 1 minute past `open_fix` so the opening-price report
    (triggered at >= open_fix) actually gets a chance to run.
    """
    if now.weekday() >= 5 or now.strftime("%Y-%m-%d") in (CFG.get("holidays") or []):
        return False
    hm = now.strftime("%H:%M")
    end = (pd.Timestamp(now.strftime("%Y-%m-%d ") + CFG["auction"]["open_fix"])
           + pd.Timedelta(minutes=1)).strftime("%H:%M")
    return CFG["auction"]["watch_start"] <= hm < end


def _auction_tick(alerted: set, preopen_sent: list) -> None:
    """One auction poll: snapshot → alerts → (at 09:25) pre-open report."""
    from .auction import auction_alerts, fetch_snapshot, preopen_report, save_snapshot
    syms = [s["sina"] for s in CFG["stocks"]] + [CFG["benchmark"]["sina"]]
    rows = fetch_snapshot(syms)
    if rows:
        save_snapshot(rows)
        for key, msg in auction_alerts(rows, alerted):
            send_feishu(msg.split("\n")[0], msg)
            print(f"[auction] alert: {key}")
    hm = datetime.now().strftime("%H:%M")
    if hm >= CFG["auction"]["open_fix"] and not preopen_sent:
        preopen_report(rows)
        preopen_sent.append(True)
        print("[auction] pre-open report sent")


def _heartbeat() -> None:
    """09:00 daily check-in: proves service + Feishu channel are alive.

    Idempotent per day (marker file), sent on weekends too per user request —
    content differs on non-trading days.
    """
    from .notify import send_feishu
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    marker = Path(ROOT) / "ledger" / f"heartbeat_{date_str}.txt"
    if marker.exists():
        return
    wd = "一二三四五六日"[now.weekday()]
    is_trading = (now.weekday() < 5
                  and date_str not in (CFG.get("holidays") or []))
    if is_trading:
        body = "\n".join([
            f"今天是交易日（周{wd}）",
            "盯这些：" + " / ".join(s["name"] for s in CFG["stocks"]),
            "09:15 开始盯集合竞价，有异动马上说；09:25 给竞价报告。",
            "盘中情况有变才打扰你，没消息 = 没事。",
        ])
    else:
        body = "\n".join([
            f"今天休市（周{wd}），不用盯盘。",
            "下个交易日 09:00 我照常报到。",
        ])
    if send_feishu(f"【早安报备】{date_str}", body):
        marker.write_text("sent")
        print("[heartbeat] sent")
    else:
        print("[heartbeat] FAILED to send — will retry next loop")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="single tick then exit")
    ap.add_argument("--force", action="store_true", help="run even outside session")
    ap.add_argument("--report", choices=["midday", "close"],
                    help="send one report now, then exit")
    args = ap.parse_args()

    if args.report:
        from .report import close_report, midday_report
        (midday_report if args.report == "midday" else close_report)()
        return 0

    states = _load_states()
    portfolio = Portfolio()   # M1: 空仓视角; positions come later (§9 open q)
    print(f"tracker started: {len(CFG['stocks'])} stocks, "
          f"strategy={CFG['strategy']['strategy_version']}, once={args.once}")

    report_date = None
    midday_done, close_done = False, False
    auction_alerted: set = set()
    preopen_sent: list = []
    while True:
        now = datetime.now()
        if report_date != now.date():
            report_date = now.date()
            midday_done = close_done = False
            auction_alerted.clear()
            preopen_sent.clear()
        in_session = trading_session(now)

        if args.once or (args.force and not in_session):
            sigs = tick(portfolio, states)
            print_board(states)
            print(f"signals: {len(sigs)}")
            return 0

        # 09:00 daily heartbeat (trading days AND weekends)
        if "09:00" <= now.strftime("%H:%M") < "09:14":
            try:
                _heartbeat()
            except Exception as e:  # noqa: BLE001
                print(f"[heartbeat] error: {e}")

        # 09:15-09:25 call auction: poll snapshot, alert, 09:25 pre-open report
        if _in_auction(now):
            try:
                _auction_tick(auction_alerted, preopen_sent)
            except Exception as e:  # noqa: BLE001
                print(f"[auction] error (retry next minute): {e}")
            time.sleep(45)
            continue

        if in_session:
            # align to minute close + poll delay
            wait = 60 - now.second + CFG["run"]["poll_delay_seconds"]
            time.sleep(max(1, wait))
            if not trading_session(datetime.now()):
                continue
            try:
                sigs = tick(portfolio, states)
                print_board(states)
                if sigs:
                    print(f"  ⚡ {len(sigs)} state change(s) -> feishu+ledger")
            except Exception as e:  # noqa: BLE001
                print(f"[tick] error (will retry next minute): {e}")
            continue

        # outside session: scheduled reports once per day, then idle
        hm = now.strftime("%H:%M")
        is_weekday = (now.weekday() < 5
                      and now.date().isoformat() not in CFG["holidays"])
        if is_weekday and not midday_done and "11:31" <= hm < "13:00":
            try:
                from .report import midday_report
                midday_report()
                print("[report] midday sent")
            except Exception as e:  # noqa: BLE001
                print(f"[report] midday failed: {e}")
            midday_done = True
        if is_weekday and not close_done and hm >= "15:01":
            try:
                from .report import close_report
                close_report()
                print("[report] close sent")
            except Exception as e:  # noqa: BLE001
                print(f"[report] close failed: {e}")
            try:
                run_backtest_hook()
            except Exception as e:  # noqa: BLE001
                print(f"[review] failed: {e}")
            close_done = True
        time.sleep(CFG["run"]["loop_interval_seconds"])


if __name__ == "__main__":
    sys.exit(main())
