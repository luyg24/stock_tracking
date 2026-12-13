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
    trend_ma_ok = all(np.isnan(ma) or price >= ma for ma in dm["trend_ma"].values())
    bias_ok = np.isnan(dm["bias_fast"]) or dm["bias_fast"] <= S["max_bias_pct"]

    evidence = _evidence(vwap, above_vwap, vr, trend, vs, cum_now, rr, ret_w,
                         pv, rel, confirmed, price, dm)
    evidence += "\n" + _price_context(hist, today, now, price, or_high, or_low)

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
                                f"买入候选失效，{why}。冷却至 {cool[11:16]}，其间不再提示入场。\n"
                                f"{evidence}",
                                portfolio, price)
        return state, []  # still valid: no state change -> no notification

    # ---- entry (guarded: chase-limit + post-invalidation cooldown) ----
    # v0.2 adds: 不缩量突破 + 日线站上 MA5 + 乖离不过大（数据缺则该门自动放行并标注）
    chase_limit = or_high * (1 + S["valid_price_tolerance"])
    in_cooldown = (state.cooldown_until is not None
                   and now.strftime("%Y-%m-%d %H:%M:%S") < state.cooldown_until)
    price_extended = not np.isnan(chase_limit) and price > chase_limit
    if (confirmed and above_vwap and vol_ok and vol_not_shrinking and rel_ok
            and ma_ok and trend_ma_ok and bias_ok and in_cutoff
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
                  f"跌回 {trigger:.3f} 或超过 {new.valid_max:.3f} 即失效，"
                  f"有效至 {new.valid_until}。\n{evidence}")
        signals = _signal(state, CANDIDATE, now, reason, portfolio, price)
        signals[0].update(valid_min=new.valid_min, valid_max=new.valid_max,
                          valid_until=new.valid_until)
        return new, signals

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
            why = ("价格跌破当日成交均价（超出缓冲范围"
                   + ("，放量下跌" if pv == "放量下跌" else f"，连续{n}根未收复")
                   + "），日内转弱")
        else:
            why = ("价格收复当日成交均价（超出缓冲范围"
                   + ("，放量上涨" if pv == "放量上涨" else f"，连续{n}根站稳")
                   + "），恢复观察")
        new = _transition(state, target, now, f"{why}; {evidence}", trigger=or_high)
        return new, _signal(state, target, now, f"{why}。\n{evidence}", portfolio, price)

    return state, []


def _price_context(hist: pd.DataFrame, today: pd.DataFrame, now: pd.Timestamp,
                   price: float, or_high: float, or_low: float) -> str:
    visible = today[today["day"] <= now].sort_values("day")
    if visible.empty:
        return "行情参考时间暂不可用"

    latest = visible.iloc[-1]["day"]
    age = int((now - latest).total_seconds())
    lines = [f"最新分钟线 {latest:%H:%M:%S}，距提醒 {age} 秒"]
    amount_window = S["vol_window_min"]
    window = visible.tail(amount_window)
    amount = pd.to_numeric(window["amount"], errors="coerce")
    minute_steps = window["day"].diff().iloc[1:]
    if (len(window) == amount_window and minute_steps.eq(pd.Timedelta(minutes=1)).all()
            and np.isfinite(amount).all() and amount.ge(0).all()):
        lines.append(f"近 {amount_window} 分钟成交额 {amount.sum() / 10_000:,.1f} 万元")
    else:
        lines.append(f"近 {amount_window} 分钟成交额暂不可用")
    high = visible["high"].max()
    close = float(visible.iloc[-1]["close"])
    if np.isfinite(high) and high > 0 and np.isfinite(close):
        lines.append(f"日内高点 {high:.3f} 元，最近收盘价较高点 {(close / high - 1) * 100:+.2f}%")

    if (latest >= pd.Timestamp(f"{now.date()} {S['open_range_end']}")
            and np.isfinite(or_high) and np.isfinite(or_low) and or_high > 0
            and latest == today["day"].max()):
        distance = (price / or_high - 1) * 100
        lines.append(f"开盘区间 {or_low:.3f}–{or_high:.3f} 元，现价较上沿 {distance:+.2f}%")
        if price > or_high:
            lines.append(f"若现价跌回突破位，跌幅约 {(1 - or_high / price) * 100:.2f}%")

    first = visible.iloc[0]
    prior = hist[hist["day"] < now.normalize()]
    if first["day"].strftime("%H:%M") in ("09:30", "09:31") and not prior.empty:
        previous_bar = prior.sort_values("day").iloc[-1]
        previous_close = float(previous_bar["close"])
        first_open = float(first["open"])
        if (previous_bar["day"].strftime("%H:%M") == "15:00"
                and np.isfinite(previous_close) and previous_close > 0
                and np.isfinite(first_open) and first_open > 0):
            change = (first_open / previous_close - 1) * 100
            lines.append(f"开盘价较最近记录的收盘价（{previous_bar['day']:%m-%d}）{change:+.2f}%")
    return "\n".join(lines)


def _evidence(vwap, above_vwap, vr, trend, vs, cum_now, rr, ret_w, pv, rel,
              confirmed, price, dm) -> str:
    """Format the observed indicators for the signal and its ledger entry."""
    if np.isnan(ret_w) or vs == "未知":
        assessment = "量价判断暂不可用"
    else:
        assessment = (f"量价判断：{pv}。近 {S['range_window_min']} 分钟涨跌 {ret_w:+.2f}%，"
                      f"量能比较 {S['vol_trend_window_min']} 分钟前 {trend:+.0f}%")
    bits = [assessment, "", "关键指标"]
    if np.isnan(vwap):
        bits.append("当日成交均价暂不可用")
    else:
        position = "高于" if above_vwap else "等于" if price == vwap else "低于"
        bits.append(f"当日成交均价 {vwap:.3f} 元，现价{position}均价")

    volume_window = S["vol_window_min"]
    if np.isnan(vr):
        bits.append(f"近 {volume_window} 分钟成交量缺少历史对照")
    else:
        bits.append(f"近 {volume_window} 分钟成交量为历史同时段的 {vr:.2f} 倍")
    if not np.isnan(trend):
        direction = "较高" if trend > 0 else "较低" if trend < 0 else "持平"
        change = f"{direction} {abs(trend):.0f}%" if trend else direction
        bits.append(f"量能比相较 {S['vol_trend_window_min']} 分钟前{change}（{vs}）")
    if not np.isnan(cum_now):
        bits.append(f"今日累计成交量为历史同时段的 {cum_now:.2f} 倍")

    if not np.isnan(rr):
        bits.append(f"近 {S['range_window_min']} 分钟振幅为历史同时段的 {rr:.2f} 倍")
    if np.isnan(rel):
        bits.append(f"相对{CFG['benchmark']['name']}的表现暂不可用")
    else:
        bits.append(f"近 {S['rel_window_min']} 分钟相对{CFG['benchmark']['name']} "
                    f"{rel:+.2f} 个百分点")
    bits.append("已确认突破开盘区间" if confirmed else "尚未确认突破开盘区间")

    if dm["days"] and not np.isnan(dm["ma_fast"]):
        ma_bit = f"{S['ma_fast']} 日均线 {dm['ma_fast']:.3f} 元"
        if not np.isnan(dm["bias_fast"]):
            ma_bit += f"，现价较均线 {dm['bias_fast']:+.1f}%"
        bits.append(ma_bit)
    else:
        bits.append("短期日线均线暂不可用")
    for window, ma in dm["trend_ma"].items():
        if np.isnan(ma) or ma <= 0:
            bits.append(f"{window} 日均线暂不可用")
        else:
            distance = (price / ma - 1) * 100
            bits.append(f"{window} 日均线 {ma:.3f} 元，现价较均线 {distance:+.2f}%")
    high, low = dm["recent_high"], dm["recent_low"]
    if np.isfinite(high) and np.isfinite(low) and low > 0:
        days = S["ma_pos_window"]
        bits.append(f"过去 {days} 个交易日高低区间 {low:.3f}–{high:.3f} 元，"
                    f"现价较区间高点 {(price / high - 1) * 100:+.2f}%")
    tr = dm["avg_true_range"]
    if np.isfinite(tr) and price > 0:
        bits.append(f"过去 {S['true_range_days']} 日平均真实波幅 {tr:.3f} 元"
                    f"（约为现价的 {tr / price * 100:.2f}%，含隔夜跳空）")
    return "\n".join(bits)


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
