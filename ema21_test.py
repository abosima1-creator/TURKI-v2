"""
TURKI-v2 Alert EMA21 Pullback Strategy Test (Separate US & SA + Slippage/Fee Deduction)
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
COST_R = 0.05  # estimated commission & slippage in R per trade


def summarize(arr):
    if not arr:
        return {"trades": 0, "avg_r": 0.0, "t_stat": 0.0}
    a = np.array(arr, dtype=float)
    avg = float(np.mean(a))
    std = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    t = (avg / (std / np.sqrt(len(a)))) if std > 0 else 0.0
    return {"trades": len(a), "avg_r": round(avg, 4), "t_stat": round(t, 2)}


def test_market(items, market_name: str, max_symbols: int = 50):
    selected = items[:max_symbols]
    all_first_half = []
    all_second_half = []
    per_symbol = []

    for x in selected:
        sym = x.get("yf_symbol", x["symbol"])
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

            net_h1 = [r - COST_R for r in res1["results"]]
            net_h2 = [r - COST_R for r in res2["results"]]
            net_full = [r - COST_R for r in full["results"]]

            all_first_half.extend(net_h1)
            all_second_half.extend(net_h2)

            s_full = summarize(net_full)
            wins_net = sum(1 for v in net_full if v > 0)
            net_win_rate = round((wins_net / len(net_full)) * 100.0, 2) if net_full else 0.0

            per_symbol.append({
                "symbol": sym,
                "market": market_name,
                "trades": s_full["trades"],
                "win_rate": net_win_rate,
                "avg_r_net": s_full["avg_r"],
                "t_stat": s_full["t_stat"],
            })
        except Exception:
            continue

    s1 = summarize(all_first_half)
    s2 = summarize(all_second_half)
    passed = (
        s1["trades"] >= MIN_TRADES and s2["trades"] >= MIN_TRADES
        and s1["avg_r"] > MIN_AVG_R and s2["avg_r"] > MIN_AVG_R
        and s1["t_stat"] >= MIN_T_STAT and s2["t_stat"] >= MIN_T_STAT
    )
    return {
        "passed": passed,
        "first_half": s1,
        "second_half": s2,
        "symbols_tested": len(per_symbol),
        "details": sorted(per_symbol, key=lambda x: x["avg_r_net"], reverse=True),
    }


def run_test(max_symbols: int = 50):
    if not os.path.exists("signals.json"):
        print("signals.json not found.")
        return

    with open("signals.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    us_res = test_market(data.get("US", []), "US", max_symbols=max_symbols)
    sa_res = test_market(data.get("SA", []), "SA", max_symbols=max_symbols)

    out = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "cost_r_deducted": COST_R,
        "passed": us_res["passed"] or sa_res["passed"],
        "US": us_res,
        "SA": sa_res,
    }

    with open("ema21_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"EMA21 Test done -> US passed={us_res['passed']}, SA passed={sa_res['passed']}")


if __name__ == "__main__":
    run_test()
