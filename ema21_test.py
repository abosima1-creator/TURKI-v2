"""
TURKI-v2 Alert EMA21 Pullback Strategy Test
"""
import json
import os
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

from upgrade import backtest

warnings.filterwarnings("ignore")

MIN_TRADES = 30
MIN_AVG_R = 0.03
MIN_T_STAT = 2.0


def run_test(max_symbols: int = 30):
    if not os.path.exists("signals.json"):
        print("signals.json not found.")
        return

    with open("signals.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    us_items = [x for x in data.get("US", []) if x.get("status", "ACTIVE") == "ACTIVE"][:max_symbols]
    symbols = [x.get("yf_symbol", x["symbol"]) for x in us_items]

    all_first_half = []
    all_second_half = []
    per_symbol = []

    for sym in symbols:
        try:
            df = yf.download(sym, period="1y", interval="1d", progress=False, auto_adjust=True)
            if df is None or df.empty or len(df) < 100:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            ema21 = df["Close"].ewm(span=21, adjust=False).mean()
            rng = (df["High"] - df["Low"]).replace(0, np.nan)
            close_pos = (df["Close"] - df["Low"]) / rng
            sig = (
                (df["Low"] <= ema21 * 1.015)
                & (df["Close"] > ema21)
                & (close_pos >= 0.5)
                & (df["Close"].shift(1) > ema21.shift(1))
            ).fillna(False)

            mid = len(df) // 2
            res1 = backtest(df.iloc[:mid], sig.iloc[:mid])
            res2 = backtest(df.iloc[mid:], sig.iloc[mid:])
            full = backtest(df, sig)

            all_first_half.extend(res1["results"])
            all_second_half.extend(res2["results"])

            per_symbol.append({
                "symbol": sym,
                "trades": full["trades"],
                "win_rate": full["win_rate"],
                "avg_r": full["avg_r"],
                "t_stat": full["t_stat"],
            })
        except Exception:
            continue

    def summarize(arr):
        if not arr:
            return {"trades": 0, "avg_r": 0.0, "t_stat": 0.0}
        a = np.array(arr, dtype=float)
        avg = float(np.mean(a))
        std = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
        t = (avg / (std / np.sqrt(len(a)))) if std > 0 else 0.0
        return {"trades": len(a), "avg_r": round(avg, 4), "t_stat": round(t, 2)}

    s1 = summarize(all_first_half)
    s2 = summarize(all_second_half)
    passed = (
        s1["trades"] >= MIN_TRADES and s2["trades"] >= MIN_TRADES
        and s1["avg_r"] > MIN_AVG_R and s2["avg_r"] > MIN_AVG_R
        and s1["t_stat"] >= MIN_T_STAT and s2["t_stat"] >= MIN_T_STAT
    )

    out = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "passed": passed,
        "first_half": s1,
        "second_half": s2,
        "symbols_tested": len(per_symbol),
        "details": sorted(per_symbol, key=lambda x: x["avg_r"], reverse=True),
    }

    with open("ema21_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"EMA21 Test done -> passed={passed}, first={s1}, second={s2}")


if __name__ == "__main__":
    run_test()
