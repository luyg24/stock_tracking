"""Quick intraday fetch: 1-min bars for today from East Money (via AKShare)."""
import sys
import akshare as ak
import pandas as pd

SYMBOLS = [
    ("588170", "ETF"),   # 科创50 ETF
    ("600371", "A"),     # 万向德农
    ("601579", "A"),     # 会稽山
]


def fetch(symbol: str, kind: str) -> pd.DataFrame:
    if kind == "ETF":
        df = ak.fund_etf_hist_min_em(symbol=symbol, period="1", adjust="")
    else:
        df = ak.stock_zh_a_hist_min_em(symbol=symbol, period="1", adjust="")
    return df


def main():
    for symbol, kind in SYMBOLS:
        try:
            df = fetch(symbol, kind)
        except Exception as e:  # noqa: BLE001
            print(f"[{symbol}] FETCH ERROR: {e}")
            continue
        if df is None or df.empty:
            print(f"[{symbol}] EMPTY")
            continue
        # normalize column names across the two endpoints
        df.columns = [str(c).lower() for c in df.columns]
        time_col = "时间" if "时间" in df.columns else "time"
        # keep only today
        ts = pd.to_datetime(df[time_col])
        today = pd.Timestamp("2026-12-10")
        df = df[ts.dt.normalize() == today]
        ts = ts.loc[df.index]
        df = df.sort_values(time_col)
        print(f"\n[{symbol}] bars today: {len(df)}  "
              f"first={df.iloc[0][time_col]}  last={df.iloc[-1][time_col]}")
        cols = [c for c in ["时间", "开盘", "收盘", "最高", "最低", "成交量", "成交额"] if c in df.columns]
        print(df[cols].tail(8).to_string(index=False))
        df.to_csv(f"data_raw/2026-12-10_{symbol}_1min.csv", index=False)


if __name__ == "__main__":
    sys.exit(main())
