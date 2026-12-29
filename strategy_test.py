"""
TURKI-v2 Alert: Comprehensive Strategy Backtest
Tests all 4 daily strategies from scanner.py using upgrade.backtest():
1) ema21_pullback     -> ارتداد EMA21
2) vsa_sos            -> اختراق VSA/SOS
3) macd_rsi           -> زخم ماكد+RSI
4) liquidity_accum    -> تجميع سيولة

Features:
- Separate evaluation for US and SA markets
- Half-split out-of-sample check (first_half / second_half)
- Net R after commission & slippage deduction (COST_R)
- Exact t-stat and win rate computed on net R results
- Saves output to strategy_results.json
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

STRATEGY_LABELS = {
    "ema21_pullback": "ارتداد EMA21",
    "vsa_sos": "اختراق VSA/SOS",
    "macd_rsi": "زخم ماكد+RSI",
    "liquidity_accum": "تجميع سيولة",
}


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)


def compute_macd_hist(series: pd.Series) -> pd.Series:
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd - signal


def build_signals(df: pd.DataFrame) -> dict[str, pd.Series]:
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].fillna(0.0).astype(float)

    ema21 = close.ewm(span=21, adjust=False).mean()
    rng = (high - low).replace(0, np.nan)
    close_pos = ((close - low) / rng).fillna(0.0)

    avg_vol_20 = vol.shift(1).rolling(20).mean().replace(0, np.nan)
    rvol = (vol / avg_vol_20).fillna(0.0)
    rsi = compute_rsi(close, 14)
    macd_hist = compute_macd_hist(close)

    # 1) ارتداد EMA21
    ema21_sig = (
        (low <= ema21 * 1.012)
        & (close > ema21)
        & (close_pos >= 0.55)
        & (rsi >= 55)
        & (low >= low.shift(1) * 0.99)
    ).fillna(False)

    # 2) اختراق VSA/SOS
    prior_high_4 = high.shift(1).rolling(4).max()
    vsa_sos_sig = (
        (rvol >= 1.35)
        & (close_pos >= 0.65)
        & (close > prior_high_4)
    ).fillna(False)

    # 3) زخم ماكد+RSI
    macd_rsi_sig = (
        (rsi >= 52)
        & (rsi <= 78)
        & (macd_hist > 0)
        & (macd_hist >= macd_hist.shift(1))
    ).fillna(False)

    # 4) تجميع سيولة
    vol_recent_3 = vol.rolling(3).mean()
    vol_base_12 = vol.shift(3).rolling(12).mean().replace(0, np.nan)
    vol_trend = (vol_recent_3 / vol_base_12).fillna(0.0)
    liq_accum_sig = (
        (vol_trend >= 1.25)
        & (close > close.shift(5))
        & (close > ema21)
        & (close_pos >= 0.50)
    ).fillna(False)

    return {
        "ema21_pullback": ema21_sig,
        "vsa_sos": vsa_sos_sig,
        "macd_rsi": macd_rsi_sig,
        "liquidity_accum": liq_accum_sig,
    }


def summarize(arr: list[float]) -> dict:
    if not arr:
        return {"trades": 0, "win_rate": 0.0, "avg_r": 0.0, "t_stat": 0.0}
    a = np.array(arr, dtype=float)
    avg = float(np.mean(a))
    std = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    t = (avg / (std / np.sqrt(len(a)))) if std > 0 else 0.0
    win_rate = float(np.mean(a > 0) * 100.0)
    return {
        "trades": int(len(a)),
        "win_rate": round(win_rate, 2),
        "avg_r": round(avg, 4),
        "t_stat": round(t, 2),
    }


def fetch_market_data(items: list[dict], max_symbols: int = 50) -> dict[str, pd.DataFrame]:
    cache = {}
    for x in items[:max_symbols]:
        sym = x.get("yf_symbol", x["symbol"])
        try:
            df = yf.download(sym, period="1y", interval="1d", progress=False, auto_adjust=True)
            if df is None or df.empty or len(df) < 100:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            cache[sym] = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
        except Exception:
            continue
    return cache


def test_market(items: list[dict], market_name: str, max_symbols: int = 50) -> dict:
    dfs = fetch_market_data(items, max_symbols=max_symbols)
    strategies_out = {}

    for strat_key, strat_label in STRATEGY_LABELS.items():
        all_h1 = []
        all_h2 = []
        per_symbol = []

        for sym, df in dfs.items():
            sigs = build_signals(df)[strat_key]
            mid = len(df) // 2

            res1 = backtest(df.iloc[:mid], sigs.iloc[:mid])
            res2 = backtest(df.iloc[mid:], sigs.iloc[mid:])
            full = backtest(df, sigs)

            # upgrade.backtest() already deducts fee_r (default 0.05) inside results;
            # keep explicit net deduction only if COST_R differs from default fee_r.
            net_h1 = [float(r) for r in res1["results"]]
            net_h2 = [float(r) for r in res2["results"]]
            net_full = [float(r) for r in full["results"]]

            all_h1.extend(net_h1)
            all_h2.extend(net_h2)

            s_full = summarize(net_full)
            per_symbol.append({
                "symbol": sym,
                "market": market_name,
                "trades": s_full["trades"],
                "win_rate": s_full["win_rate"],
                "avg_r_net": s_full["avg_r"],
                "t_stat": s_full["t_stat"],
            })

        s1 = summarize(all_h1)
        s2 = summarize(all_h2)
        passed = (
            s1["trades"] >= MIN_TRADES and s2["trades"] >= MIN_TRADES
            and s1["avg_r"] > MIN_AVG_R and s2["avg_r"] > MIN_AVG_R
            and s1["t_stat"] >= MIN_T_STAT and s2["t_stat"] >= MIN_T_STAT
        )

        strategies_out[strat_key] = {
            "label_ar": strat_label,
            "passed": passed,
            "first_half": s1,
            "second_half": s2,
            "symbols_tested": len(per_symbol),
            "details": sorted(per_symbol, key=lambda x: x["avg_r_net"], reverse=True),
        }

    return {
        "symbols_loaded": len(dfs),
        "any_passed": any(v["passed"] for v in strategies_out.values()),
        "strategies": strategies_out,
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
        "thresholds": {
            "min_trades": MIN_TRADES,
            "min_avg_r": MIN_AVG_R,
            "min_t_stat": MIN_T_STAT,
        },
        "US": us_res,
        "SA": sa_res,
    }

    with open("strategy_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("Strategy Test done -> strategy_results.json saved.")
    for mkt in ("US", "SA"):
        res = out[mkt]
        print(f"\n[{mkt}] symbols={res['symbols_loaded']}")
        for k, v in res["strategies"].items():
            h1, h2 = v["first_half"], v["second_half"]
            print(
                f"  - {k:16s} | passed={str(v['passed']):5s} "
                f"| H1: n={h1['trades']:3d}, avgR={h1['avg_r']:+.4f}, t={h1['t_stat']:+.2f} "
                f"| H2: n={h2['trades']:3d}, avgR={h2['avg_r']:+.4f}, t={h2['t_stat']:+.2f}"
            )


if __name__ == "__main__":
    run_test()
