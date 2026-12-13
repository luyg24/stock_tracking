"""Intraday analysis for the 3 stock pool symbols — first version (M1/M2 quick pass).

Outputs per symbol: open range, VWAP, position vs VWAP, volume vs same-time
baseline, 15-min relative strength vs benchmark, and a PRD-style verdict.
"""
import pandas as pd
import numpy as np

TODAY = pd.Timestamp("2026-12-10")
BASELINE_DAYS = 20  # PRD: past 20 trading days same-time median (capped by data)

# (code, name, csv path, benchmark csv path or None)
SYMBOLS = [
    ("588170", "科创半导体ETF华夏", "data_raw/sina_sh588170_1min.csv", "data_raw/bench_sh000001.csv"),
    ("600371", "万向德农", "data_raw/sina_sh600371_1min.csv", "data_raw/bench_sh000001.csv"),
    ("601579", "会稽山", "data_raw/sina_sh601579_1min.csv", "data_raw/bench_sh000001.csv"),
]

OPEN_RANGE_END = pd.Timestamp("2026-12-10 09:45:00")


def load_em(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["时间"])
    return df.rename(columns={"时间": "day", "开盘": "open", "最高": "high",
                              "最低": "low", "收盘": "close",
                              "成交量": "volume", "成交额": "amount"})[
        ["day", "open", "high", "low", "close", "volume", "amount"]]


def load_sina(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["day"])
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    return df


def load(path: str) -> pd.DataFrame:
    probe = pd.read_csv(path, nrows=1)
    if "day" in probe.columns:  # sina format (also used for saved benchmark)
        df = load_sina(path)
        df["day"] = pd.to_datetime(df["day"])
        return df.sort_values("day").reset_index(drop=True)
    return load_em(path)


def same_time_baseline(all_bars: pd.DataFrame, minute_of_day: int) -> float:
    """Median volume of the SAME 5-min window (minute_of_day-4 .. minute_of_day)
    on the prior BASELINE_DAYS trading days (PRD §3.2)."""
    d = all_bars.copy()
    d["mod"] = d["day"].dt.hour * 60 + d["day"].dt.minute
    window = d[(d["mod"] > minute_of_day - 5) & (d["mod"] <= minute_of_day)]
    per_day = window.groupby(window["day"].dt.date)["volume"].sum()
    prior = per_day[per_day.index != TODAY.date()]
    if len(prior) == 0:
        return np.nan
    return float(prior.tail(BASELINE_DAYS).median())


def vwap_today(df: pd.DataFrame, ref_price: float | None = None) -> float:
    t = df[df["day"].dt.normalize() == TODAY]
    vol = t["volume"].sum()
    amt = t["amount"].sum()
    if vol == 0 or pd.isna(amt) or vol == 0:
        return float("nan")
    v = amt / vol
    # unit guard: East Money reports ETF volume in lots (手) while amount is in
    # yuan — if implied VWAP is ~100x the traded price range, divide by 100.
    if ref_price and not np.isnan(ref_price) and ref_price > 0:
        if abs(v / ref_price - 100) < 15:
            v /= 100
        elif abs(v / ref_price - 1) > 0.5:
            return float("nan")  # unresolvable mismatch: fail loudly (PRD §B.5)
    return v


def pct_change(series: pd.Series, bars: int) -> float:
    if len(series) <= bars:
        return np.nan
    return (series.iloc[-1] / series.iloc[-1 - bars] - 1) * 100


def analyze(code: str, name: str, path: str, bench_path: str | None) -> dict:
    df = load(path)
    today = df[df["day"].dt.normalize() == TODAY]
    if today.empty:
        return {"code": code, "name": name, "error": "no data today"}

    # opening range 9:30-9:45
    opening = today[today["day"] <= OPEN_RANGE_END]
    or_high = opening["high"].max()
    or_low = opening["low"].min()

    last = today.iloc[-1]
    price = float(last["close"])
    vwap = vwap_today(df, ref_price=price)

    # volume: last 5 min vs same-time cumulative baseline
    last_mod = int(last["day"].hour * 60 + last["day"].minute)
    base = same_time_baseline(df, last_mod)
    recent = today[today["day"] > last["day"] - pd.Timedelta(minutes=5)]
    vol_5m = recent["volume"].sum()
    vol_ratio = vol_5m / base if base and not np.isnan(base) and base > 0 else np.nan

    # 15-min relative strength vs benchmark index
    rel_15m = np.nan
    bench_last = np.nan
    if bench_path:
        try:
            b = load(bench_path)
            bt = b[b["day"].dt.normalize() == TODAY]
            own_15m = pct_change(today["close"], 15)
            idx_15m = pct_change(bt["close"], 15)
            rel_15m = own_15m - idx_15m
            bench_last = float(bt.iloc[-1]["close"])
        except Exception:
            pass

    # daily change must be vs PRIOR DAY CLOSE (exchange limit basis), not vs open
    prior_day = df[df["day"].dt.normalize() < TODAY]
    prev_close = float(prior_day.iloc[-1]["close"]) if not prior_day.empty else float("nan")
    day_chg = (price / prev_close - 1) * 100 if prev_close else np.nan
    limit_up = round(prev_close * 1.1, 2) if prev_close else np.nan
    limit_down = round(prev_close * 0.9, 2) if prev_close else np.nan
    day_high = float(today["high"].max())
    day_low = float(today["low"].min())
    from_open = (price / or_high - 1) * 100 if or_high else np.nan
    dist_vwap = (price / vwap - 1) * 100 if vwap and not np.isnan(vwap) else np.nan

    # PRD-style state: A-version breakout + B-version confirmations
    closed = today[today["day"] <= last["day"]]
    over_or = closed.tail(3)["close"] > or_high
    breakout = bool(over_or.all()) and price > or_high
    above_vwap = bool(dist_vwap is not None and not np.isnan(dist_vwap) and dist_vwap > 0)
    vol_ok = bool(not np.isnan(vol_ratio) and vol_ratio > 1.0)
    rel_ok = bool(not np.isnan(rel_15m) and rel_15m > 0)

    return {
        "code": code, "name": name, "time": str(last["day"]),
        "price": price, "day_chg": day_chg, "or_high": or_high, "or_low": or_low,
        "day_high": day_high, "day_low": day_low,
        "vwap": vwap, "dist_vwap": dist_vwap, "vol_ratio": vol_ratio,
        "prev_close": prev_close, "limit_up": limit_up, "limit_down": limit_down,
        "rel_15m": rel_15m, "bench": bench_last,
        "breakout": breakout, "above_vwap": above_vwap,
        "vol_ok": vol_ok, "rel_ok": rel_ok,
        "bars": len(today),
    }


def verdict(r: dict) -> str:
    if "error" in r:
        return f"{r['name']}: 数据缺失（{r['error']}）"
    n = r["name"]
    checks = (f"突破开盘上沿={'是' if r['breakout'] else '否'}, "
              f"VWAP上方={'是' if r['above_vwap'] else '否'}"
              f"(VWAP={r['vwap']:.3f}), 量能比={r['vol_ratio']:.2f}x"
              + (f", 15m相对强度={r['rel_15m']:+.2f}pp" if not np.isnan(r["rel_15m"]) else "")
              + f", 涨停={r['limit_up']}")
    a_verdict = "突破成立(A版可入场)" if r["breakout"] else "无突破"
    b_verdict = r["breakout"] and r["above_vwap"] and r["vol_ok"] and r["rel_ok"]
    if r["breakout"] and b_verdict:
        b = "B版全部确认通过 → 买入候选"
    elif r["breakout"]:
        b = "A版突破成立，但B版确认未全过 → 观察，不追"
    else:
        b = "未突破 → 暂不操作"
    return f"{n}({r['code']}) @{r['time']} 价 {r['price']} 日内 {r['day_chg']:+.2f}% | {checks}\n  A版: {a_verdict} | B版: {b}"


def main():
    bench = "data_raw/bench_sh000001.csv"
    import os
    if not os.path.exists(bench):
        try:
            import akshare as ak
            idx = ak.stock_zh_a_hist_min_sina(symbol="sh000001", period="1", adjust="")
            idx.to_csv(bench, index=False)
            print(f"benchmark saved: {len(idx)} rows")
        except Exception as e:
            print(f"benchmark fetch failed: {e}")
    results = []
    for code, name, path, bp in SYMBOLS:
        try:
            r = analyze(code, name, path, bp if os.path.exists(bp or "") else None)
        except Exception as e:  # noqa: BLE001
            r = {"code": code, "name": name, "error": str(e)}
        results.append(r)
        print(verdict(r))
        print()
    pd.DataFrame(results).to_csv("data_raw/analysis_2026-12-10.csv", index=False)


if __name__ == "__main__":
    main()
