"""
TURKI-v2 Scanner: US & Saudi (TADAWUL) Momentum & Liquidity Radar
Outputs signals.json and integrates cleanly with upgrade.py
"""
import json
import os
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# Default Watchlists (expandable via watchlist.txt if present)
DEFAULT_US = [
    "AAPL", "MSFT", "NVDA", "TSLA", "GOOGL", "AMZN", "META", "AMD",
    "PLTR", "SMCI", "MSTR", "COIN", "SOFI", "MARA", "RIOT", "DKNG",
    "SHOP", "UBER", "NFLX", "LLY", "AVGO", "CRWD", "PANW", "SNOW"
]

DEFAULT_SA = [
    "1120.SR", "2222.SR", "2010.SR", "1180.SR", "2381.SR", "3008.SR",
    "4030.SR", "1150.SR", "1010.SR", "2350.SR", "4190.SR", "4200.SR",
    "7010.SR", "7020.SR", "7030.SR", "2020.SR", "1211.SR", "4001.SR"
]

# Quality Filters (prevents extreme/collapsed tickers from topping the radar)
MIN_PRICE_US = 2.0
MIN_PRICE_SA = 5.0
MIN_AVG_VOL_US = 300_000
MIN_AVG_VOL_SA = 50_000
MAX_ABS_ROC_PCT = 60.0  # exclude extreme crash/split artifacts


def load_watchlist():
    us, sa = list(DEFAULT_US), list(DEFAULT_SA)
    if os.path.exists("watchlist.txt"):
        with open("watchlist.txt", "r", encoding="utf-8") as f:
            for line in f:
                sym = line.strip().upper()
                if not sym or sym.startswith("#"):
                    continue
                if sym.endswith(".SR"):
                    if sym not in sa:
                        sa.append(sym)
                else:
                    if sym not in us:
                        us.append(sym)
    return us, sa


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_macd(series: pd.Series):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    return macd, signal, hist


def analyze_symbol(symbol: str, market: str):
    try:
        df = yf.download(symbol, period="3mo", interval="1d", progress=False, auto_adjust=True)
        if df is None or df.empty or len(df) < 30:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        close = df["Close"].dropna()
        vol = df["Volume"].dropna()
        if len(close) < 30 or len(vol) < 20:
            return None

        last_price = float(close.iloc[-1])
        avg_vol_20 = float(vol.iloc[-21:-1].mean())
        last_vol = float(vol.iloc[-1])

        min_p = MIN_PRICE_US if market == "US" else MIN_PRICE_SA
        min_v = MIN_AVG_VOL_US if market == "US" else MIN_AVG_VOL_SA
        if last_price < min_p or avg_vol_20 < min_v:
            return None

        rvol = last_vol / avg_vol_20 if avg_vol_20 > 0 else 0.0
        roc_5 = ((last_price / float(close.iloc[-6])) - 1.0) * 100.0
        roc_10 = ((last_price / float(close.iloc[-11])) - 1.0) * 100.0
        roc_20 = ((last_price / float(close.iloc[-21])) - 1.0) * 100.0
        weighted_roc = 0.5 * roc_5 + 0.3 * roc_10 + 0.2 * roc_20

        # Filter extreme crashes or bad data spikes
        if abs(weighted_roc) > MAX_ABS_ROC_PCT:
            return None

        rsi = float(compute_rsi(close).iloc[-1])
        macd, macd_sig, macd_hist = compute_macd(close)
        ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
        trend = "BULL" if last_price > ema21 and float(macd_hist.iloc[-1]) > 0 else (
            "WATCH" if last_price > ema21 else "BEAR"
        )

        # Balanced liquidity + momentum score
        dollar_vol = last_price * last_vol
        score = round(
            min(rvol, 10.0) * 18.0
            + max(min(weighted_roc, 25.0), -10.0) * 1.5
            + (15.0 if trend == "BULL" else (5.0 if trend == "WATCH" else 0.0)),
            2
        )

        return {
            "symbol": symbol.replace(".SR", "") if market == "SA" else symbol,
            "yf_symbol": symbol,
            "market": market,
            "price": round(last_price, 2),
            "change_pct": round(((last_price / float(close.iloc[-2])) - 1.0) * 100.0, 2),
            "rvol": round(rvol, 2),
            "avg_vol_20": int(avg_vol_20),
            "dollar_vol": round(dollar_vol, 0),
            "weighted_roc": round(weighted_roc, 2),
            "rsi": round(rsi, 1) if not np.isnan(rsi) else 50.0,
            "ema21": round(ema21, 2),
            "macd_hist": round(float(macd_hist.iloc[-1]), 4),
            "trend": trend,
            "scalp_liquidity_score": score,
        }
    except Exception:
        return None


def main():
    us_list, sa_list = load_watchlist()
    us_items = [r for s in us_list if (r := analyze_symbol(s, "US")) is not None]
    sa_items = [r for s in sa_list if (r := analyze_symbol(s, "SA")) is not None]

    # Sort by quality-filtered liquidity score descending
    us_items.sort(key=lambda x: x["scalp_liquidity_score"], reverse=True)
    sa_items.sort(key=lambda x: x["scalp_liquidity_score"], reverse=True)

    # Compute RS Rank percentile (0-100) within each market
    for items in (us_items, sa_items):
        n = len(items)
        if n > 0:
            ranked = sorted(items, key=lambda x: x["weighted_roc"])
            for idx, item in enumerate(ranked):
                item["rs_rank"] = int(round((idx / max(n - 1, 1)) * 100))

    payload = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "filters": {
            "min_price_us": MIN_PRICE_US,
            "min_price_sa": MIN_PRICE_SA,
            "max_abs_roc_pct": MAX_ABS_ROC_PCT,
        },
        "US": us_items,
        "SA": sa_items,
    }

    with open("signals.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved signals.json -> US: {len(us_items)}, SA: {len(sa_items)}")

    # Optional hook to upgrade.py
    if os.path.exists("upgrade.py"):
        try:
            import upgrade
            if hasattr(upgrade, "run"):
                upgrade.run(sys.modules[__name__])
        except Exception as e:
            print(f"[upgrade.py] hook warning: {e}")


if __name__ == "__main__":
    main()
