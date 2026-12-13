"""Signal ledger — append-only CSV (PRD 铁律 3: never update/delete)."""
from __future__ import annotations

import os

import pandas as pd

from .config import LEDGER_DIR

LEDGER_COLS = ["signal_time", "ts_code", "strategy_version", "state_from",
               "state_to", "price", "position_flag", "sellable_qty", "reason",
               "valid_min", "valid_max", "valid_until"]


def append_signals(signals: list[dict]) -> str | None:
    if not signals:
        return None
    date_str = pd.Timestamp(signals[0]["signal_time"]).date().isoformat()
    path = os.path.join(LEDGER_DIR, f"signals_{date_str}.csv")
    new = pd.DataFrame(signals)
    new = new.reindex(columns=LEDGER_COLS)
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return path


def load_signals(date_str: str) -> pd.DataFrame:
    path = os.path.join(LEDGER_DIR, f"signals_{date_str}.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=LEDGER_COLS)
    return pd.read_csv(path)
