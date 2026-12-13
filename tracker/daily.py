"""Daily EOD bars for the moving-average layer (PRD §3.2 日线均线).

I/O lives ONLY here (PRD 铁律 1 keeps strategy pure): fetch at most once per
trading day, cache to data/daily/<sina>.csv, and NEVER raise into the
strategy — a missing daily file means the MA gates are skipped and the
evidence explicitly says 「日线均线不可用」, never silently assumed (§B.5).

Sources (akshare 1.20.x names):
  股票  ak.stock_zh_a_hist_sina(period="daily", adjust="qfq")  前复权
  ETF   ak.fund_etf_hist_sina(symbol=...)                       新浪无复权序列
  指数  ak.index_zh_daily_sina(symbol=...)
qfq is anchored to the latest price, so today's intraday price stays
comparable with the MA; an ex-dividend day is still worth eyeballing (§9).
"""
from __future__ import annotations

import os
from datetime import datetime

import pandas as pd

from .config import CFG, DATA_DIR

DAILY_DIR = os.path.join(DATA_DIR, "daily")
os.makedirs(DAILY_DIR, exist_ok=True)


def _path(sina: str) -> str:
    return os.path.join(DAILY_DIR, f"{sina}.csv")


def _kind(sina: str) -> str:
    """Route a sina symbol to the right endpoint: index / etf / stock."""
    num = sina[2:] if len(sina) > 2 else ""
    if (sina.startswith("sh") and num.startswith("000")) or \
       (sina.startswith("sz") and num.startswith("399")):
        return "index"
    if num[:1] in ("1", "5"):      # 5xxxxx (sh) / 1xxxxx (sz) are funds
        return "etf"
    return "stock"


def _fetch(sina: str) -> pd.DataFrame | None:
    try:
        import akshare as ak
        kind = _kind(sina)
        if kind == "index":
            df = ak.index_zh_daily_sina(symbol=sina)
        elif kind == "etf":
            df = ak.fund_etf_hist_sina(symbol=sina)
        else:
            df = ak.stock_zh_a_hist_sina(symbol=sina, period="daily", adjust="qfq")
    except Exception as e:  # noqa: BLE001 — any source failure degrades, never raises
        print(f"[daily] fetch {sina} failed: {type(e).__name__}: {e}")
        return None
    if df is None or df.empty or "date" not in df.columns:
        return None
    out = df.rename(columns={"date": "day"})[["day", "open", "high", "low", "close"]].copy()
    out["day"] = pd.to_datetime(out["day"])
    return out.sort_values("day").reset_index(drop=True)


def _fresh(path: str) -> bool:
    """Cache counts as fresh once written today → one fetch per symbol/day."""
    if not os.path.exists(path):
        return False
    return datetime.fromtimestamp(os.path.getmtime(path)).date() == datetime.now().date()


def load_daily(now: pd.Timestamp | None = None) -> dict[str, pd.DataFrame]:
    """sina symbol -> daily bars strictly BEFORE `now`'s date.

    Today's daily row is dropped: the intraday price is authoritative and a
    mid-session daily row is only a partial snapshot.
    """
    today = (now if now is not None else pd.Timestamp.now()).normalize()
    out: dict[str, pd.DataFrame] = {}
    for item in CFG["stocks"]:
        sina = item["sina"]
        path = _path(sina)
        df = None
        if not _fresh(path):
            df = _fetch(sina)
            if df is not None:
                try:
                    df.to_csv(path, index=False)
                except Exception as e:  # noqa: BLE001 — cache write failure is non-fatal
                    print(f"[daily] cache {sina} failed: {e}")
        if df is None and os.path.exists(path):
            try:
                df = pd.read_csv(path, parse_dates=["day"])
            except Exception as e:  # noqa: BLE001
                print(f"[daily] read cache {sina} failed: {e}")
        if df is None or df.empty:
            continue
        df = df[df["day"].dt.normalize() < today]
        if not df.empty:
            out[sina] = df.reset_index(drop=True)
    return out
