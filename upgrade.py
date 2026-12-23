"""
TURKI-v2 Alert upgrade.py:
- Shared ATR/structural-aware backtest() engine with 1R partial take-profit / breakeven & fee deduction
- Risk governance rules (daily loss cap & max concurrent open-trade guard metadata)
- Automatic paper_signals.json sync from high-priority / Micro-Scalp Flow signals
"""
import json
import math
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def backtest(
    df: pd.DataFrame,
    signal_series: pd.Series,
    rr: float = 2.0,
    atr_period: int = 14,
    atr_mult: float = 1.5,
    breakeven_at_1r: bool = True,
    fee_r: float = 0.05,
):
    if df is None or df.empty or len(df) < atr_period + 10:
        return {"trades": 0, "win_rate": 0.0, "avg_r": 0.0, "t_stat": 0.0, "results": []}

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    r_results = []
    n = len(df)
    i = atr_period + 1
    while i < n - 1:
        if bool(signal_series.iloc[i]) and not pd.isna(atr.iloc[i]) and atr.iloc[i] > 0:
            entry = float(close.iloc[i])
            risk = float(atr.iloc[i]) * atr_mult
            stop = entry - risk
            target_1r = entry + risk
            target = entry + risk * rr

            moved_to_be = False
            outcome = None
            exit_idx = i + 1
            for j in range(i + 1, min(i + 25, n)):
                lo = float(low.iloc[j])
                hi = float(high.iloc[j])
                if lo <= stop:
                    outcome = 0.0 if moved_to_be else -1.0
                    exit_idx = j
                    break
                if breakeven_at_1r and hi >= target_1r:
                    stop = entry
                    moved_to_be = True
                if hi >= target:
                    outcome = rr
                    exit_idx = j
                    break
            if outcome is None:
                outcome = (float(close.iloc[min(i + 24, n - 1)]) - entry) / risk
                exit_idx = min(i + 24, n - 1)

            net_outcome = float(outcome) - float(fee_r)
            r_results.append(round(net_outcome, 4))
            i = exit_idx + 1
        else:
            i += 1

    trades = len(r_results)
    if trades == 0:
        return {"trades": 0, "win_rate": 0.0, "avg_r": 0.0, "t_stat": 0.0, "results": []}

    arr = np.array(r_results, dtype=float)
    avg_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1)) if trades > 1 else 0.0
    t_stat = (avg_r / (std_r / math.sqrt(trades))) if std_r > 0 else 0.0
    win_rate = float(np.mean(arr > 0) * 100.0)

    return {
        "trades": trades,
        "win_rate": round(win_rate, 2),
        "avg_r": round(avg_r, 4),
        "t_stat": round(t_stat, 2),
        "results": r_results,
    }


def ensure_paper_files():
    if not os.path.exists("paper_state.json"):
        state = {
            "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "initial_capital": 10000.0,
            "current_capital": 10000.0,
            "risk_per_trade_pct": 1.0,
            "daily_loss_cap_r": -3.0,
            "max_open_trades": 5,
            "min_closed_trades_for_eval": 30,
            "closed_trades": 0,
            "open_trades": 0,
        }
        with open("paper_state.json", "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    if not os.path.exists("paper_signals.json"):
        with open("paper_signals.json", "w", encoding="utf-8") as f:
            json.dump({"updated_at": None, "signals": []}, f, ensure_ascii=False, indent=2)


def sync_paper_signals():
    if not os.path.exists("signals.json"):
        return

    with open("paper_state.json", "r", encoding="utf-8") as f:
        state = json.load(f)
    max_open = int(state.get("max_open_trades", 5))

    with open("signals.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    candidates = []
    for mkt in ("SA", "US"):
        for r in data.get(mkt, []):
            if r.get("status", "ACTIVE") != "ACTIVE":
                continue
            ms = r.get("micro_scalp") or {}
            if ms.get("micro_scalp_active") or r.get("high_priority"):
                candidates.append({
                    "symbol": r.get("symbol"),
                    "name_ar": r.get("name_ar"),
                    "market": mkt,
                    "price": r.get("price"),
                    "setup": ms.get("micro_scalp_setup", "HIGH_PRIORITY"),
                    "stop": ms.get("micro_stop"),
                    "tp1": ms.get("micro_tp1"),
                    "tp2": ms.get("micro_tp2"),
                    "rvol": r.get("rvol"),
                    "score": r.get("scalp_liquidity_score", 0),
                })

    candidates.sort(key=lambda x: float(x.get("score") or 0), reverse=True)
    selected = candidates[:max_open]

    out = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "signals": selected,
    }
    with open("paper_signals.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def run(scanner_module):
    ensure_paper_files()
    sync_paper_signals()
