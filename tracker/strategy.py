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
             state: StockState, portfolio: Portfolio, now: pd.Timestamp,
             daily: pd.DataFrame | None = None) -> tuple[StockState, list[dict]]:
    """Core: bars-so-far (+ optional daily bars) -> (new state, signals).

    Signals empty if no transition. `daily` feeds the moving-average layer;
    when absent/unusable the MA gates pass but the evidence says so explicitly
    (PRD §B.5: never silently assume a missing indicator).
    """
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

    # ---- v0.2: 量能方向 / 波动幅度 / 量价四象限 / 日线均线 ----
    trend = ind.vol_trend(hist, now)                       # 量能比 10 分钟变化(%)
    vs = ind.vol_state(trend)                              # 放量 / 平稳 / 缩量
    cum_now = ind.cum_vol_ratio(hist, now)                 # 全天量能节奏
    rr = ind.range_ratio(hist, now)                        # 波动幅度 vs 历史同时段
    ret_w = ind.ret_over(today, now, S["range_window_min"])
    pv = ind.pv_tag(ret_w, vs)                             # 量价四象限
    dm = ind.daily_metrics(daily, price)                   # MA5/MA10 位置·斜率·乖离

    above_vwap = not np.isnan(vwap) and price > vwap
    vol_ok = not np.isnan(vr) and vr >= S["min_vol_ratio"]
    trend_down = not np.isnan(trend) and trend <= -S["vol_trend_down_pct"]
    vol_not_shrinking = not trend_down     # 缩量突破 = 假突破嫌疑，先不追
    rel_ok = not np.isnan(rel) and rel > 0
    confirmed = ind.breakout_confirmed(today, or_high, now)
    in_cutoff = now.strftime("%H:%M") < S["entry_cutoff"]
    ma_ok = np.isnan(dm["ma_fast"]) or price >= dm["ma_fast"]          # 站上短期均线
    bias_ok = np.isnan(dm["bias_fast"]) or dm["bias_fast"] <= S["max_bias_pct"]

    evidence = _evidence(vwap, above_vwap, vr, trend, vs, cum_now, rr, ret_w,
                         pv, rel, confirmed, price, dm)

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
    # v0.2 adds: 不缩量突破 + 日线站上 MA5 + 乖离不过大（数据缺则该门自动放行并标注）
    chase_limit = or_high * (1 + S["valid_price_tolerance"])
    in_cooldown = (state.cooldown_until is not None
                   and now.strftime("%Y-%m-%d %H:%M:%S") < state.cooldown_until)
    price_extended = not np.isnan(chase_limit) and price > chase_limit
    if (confirmed and above_vwap and vol_ok and vol_not_shrinking and rel_ok
            and ma_ok and bias_ok and in_cutoff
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
    # Price hovering right at VWAP must NOT flip state every minute. On top of
    # the deadband (v0.2 量能方向防抖), a cross needs ONE of:
    #   * 放量同向 (量价四象限 = 放量下跌/放量上涨) — real distribution or
    #     absorption shows up in volume first, so a single bar is enough; or
    #   * the cross holding for vwap_confirm_bars closed bars — a thin drift
    #     across the line never flips the state.
    # Past bars are compared against the CURRENT vwap: it moves <0.05%/min,
    # far inside the 0.3% deadband, so the approximation is safe.
    db = S["vwap_deadband_pct"] / 100.0
    if np.isnan(vwap) or vwap <= 0:
        target = state.status  # no reliable VWAP -> hold, never flap
    else:
        n = S["vwap_confirm_bars"]
        lvl_low, lvl_high = vwap * (1 - db), vwap * (1 + db)
        tail = today[today["day"] <= now].tail(n)
        held_below = len(tail) >= n and bool((tail["close"] < lvl_low).all())
        held_above = len(tail) >= n and bool((tail["close"] > lvl_high).all())
        if state.status == WEAK:
            target = WATCH if ((price > lvl_high and pv == "放量上涨") or held_above) else WEAK
        else:  # WATCH (or any non-weak, non-candidate state)
            target = WEAK if ((price < lvl_low and pv == "放量下跌") or held_below) \
                else state.status

    if target != state.status:
        if target == WEAK:
            why = ("价格跌破当日均价线(超过滞回区间"
                   + ("，放量下跌" if pv == "放量下跌" else f"，连续{n}根未收复")
                   + ")，日内转弱")
        else:
            why = ("价格收复当日均价线(超过滞回区间"
                   + ("，放量上涨" if pv == "放量上涨" else f"，连续{n}根站稳")
                   + ")，恢复观察")
        new = _transition(state, target, now, f"{why}; {evidence}", trigger=or_high)
        return new, _signal(state, target, now, f"{why}; {evidence}", portfolio, price)

    return state, []


def _evidence(vwap, above_vwap, vr, trend, vs, cum_now, rr, ret_w, pv, rel,
              confirmed, price, dm) -> str:
    """One-line audit trail for every signal: 量能水平+方向、波动幅度、量价、
    相对强弱、突破确认、日线均线（缺失时显式标注，PRD §B.5）。"""
    if np.isnan(vwap):
        bits = ["VWAP=不可算"]
    else:
        bits = [f"VWAP={vwap:.3f}({'上' if above_vwap else '下'}方)"]

    vol_bit = f"量能={vr:.2f}x" if not np.isnan(vr) else "量能=未知"
    if not np.isnan(trend):
        vol_bit += f"({trend:+.0f}%·{vs})"
    if not np.isnan(cum_now):
        vol_bit += f", 全天节奏{cum_now:.2f}x"
    bits.append(vol_bit)

    if not np.isnan(rr):
        bits.append(f"波动={rr:.2f}x")
    if not np.isnan(ret_w):
        bits.append(f"量价={pv}")
    if not np.isnan(rel):
        bits.append(f"15m相对={rel:+.2f}pp")
    bits.append(f"突破确认={'是' if confirmed else '否'}")

    if dm["days"] and not np.isnan(dm["ma_fast"]):
        pos = "站上" if price >= dm["ma_fast"] else "跌破"
        ma_bit = f"日线={pos}MA{S['ma_fast']}"
        if not np.isnan(dm["slope_pct"]):
            ma_bit += f"({dm['slope_pct']:+.1f}%/日)"
        if not np.isnan(dm["bias_fast"]):
            ma_bit += f" 乖离{dm['bias_fast']:+.1f}%"
        if not np.isnan(dm["pos20"]):
            ma_bit += f" 20日{dm['pos20'] * 100:.0f}%"
        bits.append(ma_bit)
    else:
        bits.append("日线均线不可用")
    return "; ".join(bits)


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
