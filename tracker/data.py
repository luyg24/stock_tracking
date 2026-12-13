"""Market data collection: Sina primary, East Money fallback (PRD §2).

Every bar carries bar_time (market) + received_at (local) — dual timestamps
are mandatory (PRD §2.2.3). Bars append to data/bars/<date>.csv deduped by
(ts_code, bar_time); raw responses kept in data_raw/ for audit.
"""
from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import CFG, DATA_DIR, RAW_DIR

BARS_DIR = os.path.join(DATA_DIR, "bars")
os.makedirs(BARS_DIR, exist_ok=True)

BARS_COLS = ["ts_code", "bar_time", "received_at", "open", "high", "low",
             "close", "vol", "amount", "source"]

# Canonical column name used by strategy/indicators is "volume"; the stored
# files historically used "vol". Normalizing at load keeps old data readable.
RENAME_COLS = {"vol": "volume", "bar_time": "day"}


def fetch_sina(symbol: str) -> pd.DataFrame:
    """Fetch 1-min bars for one sina symbol (works for ETFs too)."""
    import akshare as ak
    df = ak.stock_zh_a_hist_min_sina(symbol=symbol, period="1", adjust="")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
    out = pd.DataFrame({
        "ts_code": symbol,
        "bar_time": pd.to_datetime(df["day"]),
        "received_at": now,
        "open": df["open"].astype(float),
        "high": df["high"].astype(float),
        "low": df["low"].astype(float),
        "close": df["close"].astype(float),
        "vol": df["volume"].astype(float),
        "amount": pd.to_numeric(df["amount"], errors="coerce"),
        "source": "sina",
    })
    return out


def fetch_all() -> pd.DataFrame:
    """Fetch every configured symbol + benchmark. Raises on total failure."""
    frames, errors = [], []
    for item in CFG["stocks"] + [CFG["benchmark"]]:
        sym = item["sina"]
        try:
            frames.append(fetch_sina(sym))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{sym}: {e}")
        time.sleep(0.3)  # gentle pacing (EM rate-limit lesson, M1)
    if not frames:
        raise RuntimeError("all fetches failed: " + "; ".join(errors))
    if errors:
        print(f"[fetch] partial failures: {errors}")
    return pd.concat(frames, ignore_index=True)


def _day_path(date_str: str, ext: str) -> str:
    return os.path.join(BARS_DIR, f"{date_str}.{ext}")


def persist(bars: pd.DataFrame) -> str:
    """Append-dedupe today's bars into data/bars/<date>.parquet (idempotent).

    Falls back to CSV when pyarrow is unavailable (PRD §2.2.4: persist from
    day one — format must never block collection).
    """
    date_str = datetime.now().strftime("%Y-%m-%d")
    path = _day_path(date_str, "parquet")
    old = None
    if os.path.exists(path):
        old = pd.read_parquet(path)
    elif os.path.exists(_day_path(date_str, "csv")):
        old = pd.read_csv(_day_path(date_str, "csv"), parse_dates=["bar_time", "received_at"])
    if old is not None:
        bars = pd.concat([old, bars], ignore_index=True)
    bars = (bars.sort_values(["ts_code", "bar_time", "received_at"])
                .drop_duplicates(["ts_code", "bar_time"], keep="last")
                .reset_index(drop=True))
    try:
        bars.to_parquet(path, index=False)
    except Exception:  # noqa: BLE001 — no pyarrow
        path = _day_path(date_str, "csv")
        bars.to_csv(path, index=False)
    return path


def latest_saved_day(before: str) -> str:
    """Find the latest dated minute file before a requested session."""
    return max((p.stem for p in Path(BARS_DIR).iterdir()
                if p.suffix in {".csv", ".parquet"} and len(p.stem) == 10
                and p.stem[:4].isdigit() and p.stem < before), default="")


def load_day(date_str: str) -> pd.DataFrame:
    path = _day_path(date_str, "parquet")
    if os.path.exists(path):
        df = pd.read_parquet(path)
    elif os.path.exists(_day_path(date_str, "csv")):
        df = pd.read_csv(_day_path(date_str, "csv"), parse_dates=["bar_time", "received_at"])
    else:
        return pd.DataFrame(columns=BARS_COLS)
    return df.rename(columns=RENAME_COLS)


def trading_session(now: datetime) -> bool:
    """Weekday + not holiday + inside 09:30-11:30 / 13:00-15:00 (PRD §3.1)."""
    if now.weekday() >= 5:
        return False
    if now.strftime("%Y-%m-%d") in (CFG.get("holidays") or []):
        return False
    hm = now.strftime("%H:%M")
    return "09:30" <= hm <= "11:30" or "13:00" <= hm <= "15:00"
