"""Midday & close reports: plain-language summaries pushed via Feishu.

Midday (11:31): morning review + hot sectors (what to watch this afternoon).
Close (15:01): full-day review + auto-graded verdict on every opinion given.

Plain-language rule (user requirement): no jargon like "K线超龄" — write
what a person would say to a friend holding these stocks.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CFG, ROOT as CFG_ROOT
from .data import load_day
from . import indicators as ind
from .notify import send_feishu

CFG_ROOT = str(CFG_ROOT)


def _fmt_pct(x: float) -> str:
    return f"{x:+.2f}%"


def _stock_sections(hist: pd.DataFrame, codes: dict[str, str],
                    until: str | None = None) -> list[str]:
    """Per-stock plain-language paragraph, morning or full day."""
    lines = []
    bench = hist[hist["ts_code"] == CFG["benchmark"]["sina"]]
    bench_day = _slice(bench, until)
    idx_chg = _day_change(bench_day, _prev_close(bench))

    for sym, label in codes.items():
        sub = hist[hist["ts_code"] == sym]
        day = _slice(sub, until)
        if day.empty:
            lines.append(f"· {label}：上午没拿到数据")
            continue
        chg = _day_change(day, _prev_close(sub))
        open_px, last = float(day.iloc[0]["open"]), float(day.iloc[-1]["close"])
        high, low = float(day["high"].max()), float(day["low"].min())

        # vs benchmark, plain words
        if chg - idx_chg > 1:
            vs = "明显跑赢大盘"
        elif chg - idx_chg > 0.3:
            vs = "略强于大盘"
        elif chg - idx_chg < -1:
            vs = "明显跑输大盘"
        elif chg - idx_chg < -0.3:
            vs = "略弱于大盘"
        else:
            vs = "跟大盘差不多"

        # intraday shape: where is price vs day range
        rng = high - low
        pos = (last - low) / rng if rng > 0 else 0.5
        if pos > 0.8:
            shape = "收在全天高位附近，偏强"
        elif pos < 0.2:
            shape = "收在全天低位附近，偏弱"
        else:
            shape = "处在全天中间位置"

        lines.append(
            f"· {label}：{_fmt_pct(chg)}（{open_px:.3f} 开，最新 {last:.3f}，"
            f"最高 {high:.3f} / 最低 {low:.3f}），{vs}，{shape}"
            f"{_vol_words(sub, day)}")
    return lines


def _vol_words(sub: pd.DataFrame, day: pd.DataFrame) -> str:
    """量能方向 + 波动幅度，人话表述（PRD §3.6 不许术语）。

    算不出来就返回空串——报告永不因某个指标失败而中断（§B.5）。
    """
    if day.empty or sub.empty:
        return ""
    try:
        now = day.iloc[-1]["day"]
        s = CFG["strategy"]
        out = ""
        trend = ind.vol_trend(sub, now)
        if not np.isnan(trend):
            if trend >= s["vol_trend_up_pct"]:
                out += "，成交量较10分钟前明显放大"
            elif trend <= -s["vol_trend_down_pct"]:
                out += "，成交量较10分钟前明显萎缩"
            else:
                out += "，成交量较10分钟前变化不大"
        rr = ind.range_ratio(sub, now)
        if not np.isnan(rr) and rr >= 1.5:
            out += "，波动明显大于平时"
        return out
    except Exception:  # noqa: BLE001
        return ""


def _slice(df: pd.DataFrame, until: str | None) -> pd.DataFrame:
    day = df[df["day"].dt.normalize() == pd.Timestamp(datetime.now().strftime("%Y-%m-%d"))]
    if until:
        day = day[day["day"] <= pd.Timestamp(f"{datetime.now():%Y-%m-%d} {until}")]
    return day


def _prev_close(df: pd.DataFrame) -> float | None:
    """昨日收盘价 — 涨幅的唯一正确基准（低开/高开都不失真）。"""
    prior = df[df["day"].dt.normalize() < pd.Timestamp(datetime.now().strftime("%Y-%m-%d"))]
    if prior.empty:
        return None
    return float(prior.iloc[-1]["close"])


def _day_change(day: pd.DataFrame, prev_close: float | None) -> float:
    """Change vs PREVIOUS CLOSE (exchange convention), not vs today's open."""
    if day.empty:
        return 0.0
    last = float(day.iloc[-1]["close"])
    if prev_close:
        return (last / prev_close - 1) * 100
    # no prior data (e.g. brand-new): fall back to open, and caller should note it
    return (last / float(day.iloc[0]["open"]) - 1) * 100 if len(day) else 0.0


def _hot_sectors() -> str:
    """Sector ranking, East Money first / Sina fallback. Failure never blocks
    the report but is always stated (never silently dropped, PRD §B.5)."""
    try:
        import akshare as ak
        try:
            df = ak.stock_board_industry_name_em()
            df = df.sort_values("涨跌幅", ascending=False)
            top = df.head(3)[["板块名称", "涨跌幅"]].values.tolist()
            bot = df.tail(2)[["板块名称", "涨跌幅"]].values.tolist()
        except Exception:  # noqa: BLE001 — EM rate-limited, try sina
            df = ak.stock_sector_spot(indicator="新浪行业")
            df = df.sort_values("涨跌幅", ascending=False)
            top = df.head(3)[["板块", "涨跌幅"]].values.tolist()
            bot = df.tail(2)[["板块", "涨跌幅"]].values.tolist()
        t = "、".join(f"{n}({v:+.1f}%)" for n, v in top)
        b = "、".join(f"{n}({v:+.1f}%)" for n, v in bot)
        return f"领涨：{t}\n领跌：{b}"
    except Exception as e:  # noqa: BLE001
        return f"板块数据暂缺（{type(e).__name__}），不影响个股监控"


def _labels() -> dict[str, str]:
    return {s["sina"]: s["name"] for s in CFG["stocks"]}


def _already_sent(kind: str) -> bool:
    """Idempotency guard: one midday/close report per day even across restarts."""
    marker = Path(CFG_ROOT) / "ledger" / f"report_sent_{datetime.now():%Y-%m-%d}.txt"
    if marker.exists() and kind in marker.read_text().split(","):
        return True
    existing = marker.read_text() if marker.exists() else ""
    marker.write_text(",".join(filter(None, [existing, kind])).lstrip(","))
    return False


def midday_report() -> None:
    if _already_sent("midday"):
        return
    date_str = datetime.now().strftime("%Y-%m-%d")
    hist = load_day(date_str)
    body = ["【上午走势】"]
    body += _stock_sections(hist, _labels(), until="11:30:00")
    body += ["", "【热点方向】", _hot_sectors()]
    body += ["", "下午盯什么：开盘半小时方向 + 是否放量，有变化随时提醒。"]
    send_feishu(f"【午盘报告】{date_str} 上午总结", "\n".join(body))


def close_report() -> None:
    if _already_sent("close"):
        return
    date_str = datetime.now().strftime("%Y-%m-%d")
    hist = load_day(date_str)
    body = ["【全天走势】"]
    body += _stock_sections(hist, _labels())
    body += ["", "【热点方向】", _hot_sectors()]
    # opinion grading comes from scripts/backtest_day.py via runner hook
    send_feishu(f"【收盘报告】{date_str}", "\n".join(body))
