"""Attach optional live market observations to outgoing signals."""
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import datetime
from math import isfinite

from .config import CFG
from .strategy import PAUSED

_sector_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sector")
_sector_request: Future | None = None


def _sectors() -> dict[str, float]:
    import akshare as ak

    frame = ak.stock_board_industry_name_em()
    rates = {}
    for name, rate in frame[["板块名称", "涨跌幅"]].itertuples(index=False, name=None):
        try:
            rate = float(rate)
        except (TypeError, ValueError):
            continue
        if isfinite(rate):
            rates[str(name)] = rate
    return rates


def _sector_line(code: str, quote: dict, rates: dict[str, float]) -> str:
    names = CFG["sector_map"].get(code, [])
    for name in [names] if isinstance(names, str) else names:
        # Only use exact configured matches. An ambiguous name is not a proxy.
        if name in rates:
            previous, current = quote.get("prev_close", 0), quote.get("current", 0)
            if not all(isfinite(p) and p > 0 for p in (previous, current)):
                break
            difference = (current / previous - 1) * 100 - rates[name]
            return (f"东财板块对照 {name} 今日 {rates[name]:+.2f}%，"
                    f"标的较板块 {difference:+.2f} 个百分点")
    return "行业或主题板块对照暂不可用"


def _book_line(quote: dict) -> str:
    bids, asks = quote.get("bids", []), quote.get("asks", [])
    if not bids or not asks:
        return "盘口报价暂不可用"
    bid, bid_size = bids[0]
    ask, ask_size = asks[0]
    if not all(isfinite(v) and v > 0 for v in (bid, bid_size, ask, ask_size)) or ask < bid:
        return "买卖一档报价不完整，暂无法计算价差"

    def depth(levels: list[tuple[float, float]]) -> float:
        return sum(price * size for price, size in levels
                   if isfinite(price) and isfinite(size) and price > 0 and size > 0)

    gap = ask - bid
    return (f"买一 {bid:.3f} 元，卖一 {ask:.3f} 元，"
            f"价差 {gap:.3f} 元（{gap / ((bid + ask) / 2):.2%}）\n"
            f"买卖各前五档显示挂单金额：买 {depth(bids) / 10_000:,.2f} 万元，"
            f"卖 {depth(asks) / 10_000:,.2f} 万元")


def _fresh_quote(quote: dict, now: datetime) -> bool:
    try:
        timestamp = datetime.fromisoformat(f"{quote['date']} {quote['time']}")
        return 0 <= (now - timestamp).total_seconds() <= 60
    except (KeyError, ValueError):
        return False


def add_market_context(signals: list[dict]) -> None:
    """Fetch one batch at signal time. Missing context never prevents delivery."""
    from .auction import fetch_snapshot

    global _sector_request
    symbols = {stock["code"]: stock["sina"] for stock in CFG["stocks"]}
    active = [(s, s["ts_code"].split(".", 1)[0]) for s in signals if s["state_to"] != PAUSED]
    requested = {symbols[code] for _, code in active if code in symbols}
    if not requested:
        return
    if _sector_request is None or _sector_request.done():
        _sector_request = _sector_pool.submit(_sectors)
        sector_request = _sector_request
    else:
        sector_request = None

    try:
        snapshots = {row["ts_code"]: row for row in fetch_snapshot(sorted(requested), timeout=3)}
    except Exception as exc:
        print(f"[context] quote unavailable: {type(exc).__name__}")
        snapshots = {}

    sectors = {}
    if sector_request is not None and wait([sector_request], timeout=1).done:
        try:
            sectors = sector_request.result()
        except Exception as exc:
            print(f"[context] sector unavailable: {type(exc).__name__}")

    now = datetime.now()
    for signal, code in active:
        quote = snapshots.get(symbols.get(code), {})
        if _fresh_quote(quote, now):
            detail = [f"新浪盘口快照 {quote['time']}", _book_line(quote),
                      _sector_line(code, quote, sectors)]
        else:
            detail = ["盘口报价缺失或超时，行业相对表现暂不可用"]
        signal["reason"] += "\n" + "\n".join(detail)
