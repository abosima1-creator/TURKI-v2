"""
TURKI-v2 Pro Scanner:
- US & Saudi (TADAWUL) momentum, liquidity, VSA/VWAP, EMA21 & RS strategies
- Arabic names & symbols support
- Exports signals.json + intraday/daily candle files under chart_data/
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

SA_NAMES = {
    "1120": "الراجحي",
    "2222": "أرامكو السعودية",
    "2010": "سابك",
    "1180": "الأهلي",
    "2381": "الحفر العربية",
    "3008": "الكثيري",
    "4030": "البحري",
    "1150": "الإنماء",
    "1010": "الرياض",
    "2350": "كيان السعودية",
    "4190": "جرير",
    "4200": "الدريس",
    "7010": "STC",
    "7020": "موبايلي",
    "7030": "زين السعودية",
    "2020": "سافكو",
    "1211": "معادن",
    "4001": "أسواق العثيم",
}

US_NAMES = {
    "AAPL": "أبل",
    "MSFT": "مايكروسوفت",
    "NVDA": "إنفيديا",
    "TSLA": "تسلا",
    "GOOGL": "قوقل",
    "AMZN": "أمازون",
    "META": "ميتا",
    "AMD": "إيه إم دي",
    "PLTR": "بالانتير",
    "SMCI": "سوبر مايكرو",
    "MSTR": "ستراتيجي",
    "COIN": "كوين بيس",
    "SOFI": "صوفي",
    "MARA": "ماراثون",
    "RIOT": "رايوت",
    "DKNG": "دراف كينغز",
    "SHOP": "شوبيفاي",
    "UBER": "أوبر",
    "NFLX": "نتفليكس",
    "LLY": "إيلي ليلي",
    "AVGO": "برودكوم",
    "CRWD": "كراود سترايك",
    "PANW": "بالو ألتو",
    "SNOW": "سنوفليك",
}

DEFAULT_US = list(US_NAMES.keys())
DEFAULT_SA = [f"{k}.SR" for k in SA_NAMES.keys()]

MIN_PRICE_US = 2.0
MIN_PRICE_SA = 5.0
MIN_AVG_VOL_US = 300_000
MIN_AVG_VOL_SA = 50_000
MAX_ABS_ROC_PCT = 60.0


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


def fetch_candles(yf_symbol: str):
    """Fetch intraday (15m/5d) with daily (3mo/1d) fallback for static chart_data."""
    candles = []
    timeframe = "15m"
    try:
        df_intra = yf.download(yf_symbol, period="5d", interval="15m", progress=False, auto_adjust=True)
        if df_intra is not None and not df_intra.empty and len(df_intra) >= 15:
            if isinstance(df_intra.columns, pd.MultiIndex):
                df_intra.columns = df_intra.columns.get_level_values(0)
            for idx, row in df_intra.tail(120).iterrows():
                ts = int(pd.Timestamp(idx).timestamp())
                candles.append({
                    "time": ts,
                    "open": round(float(row["Open"]), 2),
                    "high": round(float(row["High"]), 2),
                    "low": round(float(row["Low"]), 2),
                    "close": round(float(row["Close"]), 2),
                    "volume": int(row["Volume"]) if not pd.isna(row["Volume"]) else 0,
                })
            return timeframe, candles
    except Exception:
        pass

    timeframe = "1d"
    df_day = yf.download(yf_symbol, period="3mo", interval="1d", progress=False, auto_adjust=True)
    if df_day is not None and not df_day.empty:
        if isinstance(df_day.columns, pd.MultiIndex):
            df_day.columns = df_day.columns.get_level_values(0)
        for idx, row in df_day.tail(60).iterrows():
            ts = int(pd.Timestamp(idx).timestamp())
            candles.append({
                "time": ts,
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row["Volume"]) if not pd.isna(row["Volume"]) else 0,
            })
    return timeframe, candles


def detect_strategies(close: pd.Series, high: pd.Series, low: pd.Series, vol: pd.Series, rvol: float, rsi: float, macd_hist: pd.Series):
    tags = []
    ema21 = close.ewm(span=21, adjust=False).mean()
    last_c = float(close.iloc[-1])
    last_e = float(ema21.iloc[-1])

    # 1. EMA21 Pullback Bounce
    if float(low.iloc[-1]) <= last_e * 1.01 and last_c > last_e and float(close.iloc[-2]) >= float(ema21.iloc[-2]) * 0.99:
        tags.append("ارتداد EMA21")

    # 2. VSA / SOS (Strong close + RVOL spike)
    rng = max(float(high.iloc[-1]) - float(low.iloc[-1]), 1e-6)
    close_pos = (last_c - float(low.iloc[-1])) / rng
    if rvol >= 1.35 and close_pos >= 0.65 and last_c > float(close.iloc[-2]):
        tags.append("اختراق VSA/SOS")

    # 3. Momentum RSI + MACD
    if rsi >= 55 and float(macd_hist.iloc[-1]) > 0 and float(macd_hist.iloc[-1]) >= float(macd_hist.iloc[-2]):
        tags.append("زخم ماكد+RSI")

    # 4. Volume Accumulation
    vol_trend = float(vol.iloc[-3:].mean()) / max(float(vol.iloc[-15:-3].mean()), 1.0)
    if vol_trend >= 1.25 and last_c > float(close.iloc[-6]):
        tags.append("تجميع سيولة")

    return tags or ["مراقبة عامة"]


def analyze_symbol(symbol: str, market: str):
    try:
        df = yf.download(symbol, period="3mo", interval="1d", progress=False, auto_adjust=True)
        if df is None or df.empty or len(df) < 30:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        close = df["Close"].dropna()
        high = df["High"].reindex(close.index).ffill()
        low = df["Low"].reindex(close.index).ffill()
        vol = df["Volume"].reindex(close.index).fillna(0)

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

        if abs(weighted_roc) > MAX_ABS_ROC_PCT:
            return None

        rsi = float(compute_rsi(close).iloc[-1])
        macd, macd_sig, macd_hist = compute_macd(close)
        ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])

        if last_price > ema21 and float(macd_hist.iloc[-1]) > 0:
            trend = "BULL"
        elif last_price >= ema21 * 0.985:
            trend = "WATCH"
        else:
            trend = "BEAR"

        strategies = detect_strategies(close, high, low, vol, rvol, rsi, macd_hist)

        score = round(
            min(rvol, 10.0) * 18.0
            + max(min(weighted_roc, 25.0), -10.0) * 1.5
            + (15.0 if trend == "BULL" else (5.0 if trend == "WATCH" else 0.0))
            + (len([t for t in strategies if t != "مراقبة عامة"]) * 4.0),
            2,
        )

        code = symbol.replace(".SR", "") if market == "SA" else symbol
        ar_name = SA_NAMES.get(code, code) if market == "SA" else US_NAMES.get(code, code)

        # Save intraday/daily candle file for live chart modal
        tf, candles = fetch_candles(symbol)
        os.makedirs("chart_data", exist_ok=True)
        chart_file = f"chart_data/{code}.json"
        with open(chart_file, "w", encoding="utf-8") as cf:
            json.dump({"symbol": code, "name_ar": ar_name, "timeframe": tf, "candles": candles}, cf)

        return {
            "symbol": code,
            "name_ar": ar_name,
            "yf_symbol": symbol,
            "market": market,
            "price": round(last_price, 2),
            "change_pct": round(((last_price / float(close.iloc[-2])) - 1.0) * 100.0, 2),
            "rvol": round(rvol, 2),
            "avg_vol_20": int(avg_vol_20),
            "weighted_roc": round(weighted_roc, 2),
            "rsi": round(rsi, 1) if not np.isnan(rsi) else 50.0,
            "ema21": round(ema21, 2),
            "macd_hist": round(float(macd_hist.iloc[-1]), 4),
            "trend": trend,
            "strategies": strategies,
            "timeframe": tf,
            "scalp_liquidity_score": score,
        }
    except Exception:
        return None


def main():
    us_list, sa_list = load_watchlist()
    us_items = [r for s in us_list if (r := analyze_symbol(s, "US")) is not None]
    sa_items = [r for s in sa_list if (r := analyze_symbol(s, "SA")) is not None]

    us_items.sort(key=lambda x: x["scalp_liquidity_score"], reverse=True)
    sa_items.sort(key=lambda x: x["scalp_liquidity_score"], reverse=True)

    for items in (us_items, sa_items):
        n = len(items)
        if n > 0:
            ranked = sorted(items, key=lambda x: x["weighted_roc"])
            for idx, item in enumerate(ranked):
                item["rs_rank"] = int(round((idx / max(n - 1, 1)) * 100))

    payload = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "US": us_items,
        "SA": sa_items,
    }

    with open("signals.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved signals.json -> US: {len(us_items)}, SA: {len(sa_items)}")

    if os.path.exists("upgrade.py"):
        try:
            import upgrade
            if hasattr(upgrade, "run"):
                upgrade.run(sys.modules[__name__])
        except Exception as e:
            print(f"[upgrade.py] hook warning: {e}")


if __name__ == "__main__":
    main()
