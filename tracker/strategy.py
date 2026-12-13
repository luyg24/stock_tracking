"""Strategy state machine — the single pure function used by live & replay.

PRD 铁律 1 & 2: given "bars received so far" + portfolio state + config,
return (new_state, signals). No clock access except via passed `now`,
no I/O, no mutation of inputs. Every emitted signal carries reason_json,
valid price range and expiry (PRD 附录 B.4).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from .config import CFG
from . import indicators as ind

S = CFG["strategy"]

# --- states (走势状态, PRD §3.5) ---
WATCH = "观察"             # no breakout
CANDIDATE = "买入候选"      # breakout + B-version confirmations
WEAK = "日内走弱"           # below VWAP after breakout day / no entry
PAUSED = "行情异常"         # stale or missing data (PRD §B.5)


@dataclass
class StockState:
    ts_code: str
    status: str = WATCH
    since: str | None = None          # when status was entered
    trigger_price: float | None = None   # breakout level (entry/exit key)
    valid_min: float | None = None
    valid_max: float | None = None
    valid_until: str | None = None
    cooldown_until: str | None = None   # after invalidation: no re-entry before this
    last_reason: str = ""
    version: str = S["strategy_version"]
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Portfolio:
    """Account state (PRD §3.5 matrix). M1: manual entry, default empty."""
    sellable_qty: int = 0
    today_bought_qty: int = 0
    cost: float | None = None
    buy_reason: str = ""
    invalidation_price: float | None = None

    @property
    def position_flag(self) -> str:
        if self.today_bought_qty and not self.sellable_qty:
            return "当日新买"
        if self.sellable_qty:
            return "有可卖持仓"
        return "空仓"


def evaluate(ts_code: str, hist: pd.DataFrame, bench: pd.DataFrame,
             state: StockState, portfolio: Portfolio, now: pd.Timestamp) -> tuple[StockState, list[dict]]:
    """Core: bars-so-far -> (new state, signals). Signals empty if no transition."""
    today = hist[hist["day"].dt.normalize() == now.normalize()]
    bench_today = bench[bench["day"].dt.normalize() == now.normalize()]

    # ---- data validity gate (PRD §3.5 row 4) ----
    if today.empty or ind.is_stale(today, now):
        reason = "最新分钟线缺失或超龄，暂停新建议" if state.status != PAUSED else state.last_reason
        if state.status != PAUSED:
            return _transition(state, PAUSED, now, reason, trigger=None, hist=today), \
                _signal(state, PAUSED, now, reason, portfolio, None)
        return state, []

    last = today.iloc[-1]
    price = float(last["close"])
    or_high, or_low = ind.opening_range(today)
    vwap = ind.vwap(today)
    vr = ind.vol_ratio(hist, now)
    rel = ind.rel_strength(today, bench_today, now)

    above_vwap = not np.isnan(vwap) and price > vwap
    vol_ok = not np.isnan(vr) and vr >= S["min_vol_ratio"]
    rel_ok = not np.isnan(rel) and rel > 0
    confirmed = ind.breakout_confirmed(today, or_high, now)
    in_cutoff = now.strftime("%H:%M") < S["entry_cutoff"]

    evidence = (f"VWAP={vwap:.3f}({'上' if above_vwap else '下'}方); "
                f"量能={vr:.2f}x; 15m相对={rel:+.2f}pp; "
                f"突破确认={'是' if confirmed else '否'}") if not np.isnan(vwap) else "VWAP不可算"

    # ---- exit / invalidation first (highest priority, PRD §3.5) ----
    if state.status == CANDIDATE:
        expired = now.strftime("%H:%M:%S") > (state.valid_until or "23:59:59")
        fell_back = price < (state.trigger_price or 0)
        out_of_range = price > (state.valid_max or float("inf"))
        if fell_back or expired or out_of_range:
            why = (f"跌回触发位 {state.trigger_price}" if fell_back else
                   f"超出有效价格上限 {state.valid_max}" if out_of_range else
                   f"信号过期(有效期至 {state.valid_until})")
            cool = (now + pd.Timedelta(minutes=S["entry_cooldown_min"])) \
                       .strftime("%Y-%m-%d %H:%M:%S")
            new = replace(_transition(state, _post_candidate_status(above_vwap), now,
                                      f"候选失效: {why}; {evidence}",
                                      trigger=state.trigger_price),
                          cooldown_until=cool)
            return new, _signal(state, new.status, now,
                                f"买入候选失效: {why}; {evidence}。"
                                f"冷却至 {cool[11:16]}，其间不再提示入场",
                                portfolio, price)
        return state, []  # still valid: no state change -> no notification

    # ---- entry (guarded: chase-limit + post-invalidation cooldown) ----
    chase_limit = or_high * (1 + S["valid_price_tolerance"])
    in_cooldown = (state.cooldown_until is not None
                   and now.strftime("%Y-%m-%d %H:%M:%S") < state.cooldown_until)
    price_extended = not np.isnan(chase_limit) and price > chase_limit
    if (confirmed and above_vwap and vol_ok and rel_ok and in_cutoff
            and not in_cooldown and not price_extended):
        trigger = or_high
        new = replace(
            state,
            status=CANDIDATE,
            since=now.strftime("%Y-%m-%d %H:%M:%S"),
            trigger_price=round(trigger, 4),
            valid_min=round(trigger, 4),
            valid_max=round(trigger * (1 + S["valid_price_tolerance"]), 4),
            valid_until=(now + pd.Timedelta(minutes=S["valid_minutes"]))
                        .strftime("%Y-%m-%d %H:%M:%S"),
            last_reason=evidence,
        )
        reason = (f"突破开盘区间上沿 {or_high:.3f} 并连续{S['confirm_bars']}分钟站稳; "
                  f"{evidence}; 跌回 {trigger:.3f} 或超过 {new.valid_max:.3f} "
                  f"或 {new.valid_until[11:]} 前未涨则失效")
        return new, _signal(state, CANDIDATE, now, reason, portfolio, price)

    # ---- ordinary status (watch / weak) with hysteresis (deadband) ----
    # Price hovering right at VWAP must NOT flip state every minute: only
    # cross when clearly beyond the deadband, otherwise keep current status.
    db = S["vwap_deadband_pct"] / 100.0
    if np.isnan(vwap) or vwap <= 0:
        target = state.status  # no reliable VWAP -> hold, never flap
    elif state.status == WEAK:
        target = WATCH if price > vwap * (1 + db) else WEAK
    else:  # WATCH (or any non-weak, non-candidate state)
        target = WEAK if price < vwap * (1 - db) else state.status

    if target != state.status:
        why = ("价格跌破当日均价线(超过滞回区间)，日内转弱" if target == WEAK
               else "价格收复当日均价线(超过滞回区间)，恢复观察")
        new = _transition(state, target, now, f"{why}; {evidence}", trigger=or_high)
        return new, _signal(state, target, now, f"{why}; {evidence}", portfolio, price)

    return state, []


def _post_candidate_status(above_vwap: bool) -> str:
    return WATCH if above_vwap else WEAK

def _transition(state: StockState, status: str, now: pd.Timestamp,
                reason: str, trigger: float | None, hist: pd.DataFrame | None = None) -> StockState:
    return replace(state, status=status,
                   since=now.strftime("%Y-%m-%d %H:%M:%S"),
                   trigger_price=trigger if trigger is not None else state.trigger_price,
                   last_reason=reason)


def _signal(old: StockState, new_status: str, now: pd.Timestamp, reason: str,
            portfolio: Portfolio, price: float | None) -> list[dict]:
    """One ledger row per state transition (PRD §4.5 信号账本)."""
    return [{
        "ts_code": old.ts_code,
        "strategy_version": S["strategy_version"],
        "state_from": old.status,
        "state_to": new_status,
        "signal_time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "price": price,
        "position_flag": portfolio.position_flag,
        "sellable_qty": portfolio.sellable_qty,
        "reason": reason,
    }]
