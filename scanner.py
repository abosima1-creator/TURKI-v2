"""
TURKI-v2 Alert Scanner:
- US & Saudi (TADAWUL) momentum, liquidity, VSA/SOS, EMA21, RS & Micro-Scalp Flow strategies
- Regime & MTF (15m/1h) confirmation + EMA21 distance % + liquidity-weighted score
- Keeps filtered/below-threshold watchlist stocks under `status: "FILTERED"` instead of dropping them silently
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

try:
    from micro_scalp_engine import compute_micro_scalp
except Exception:
    compute_micro_scalp = None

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

MIN_PRICE_US = 3.0
MIN_PRICE_SA = 5.0
MIN_AVG_VOL_US = 300_000
MIN_AVG_VOL_SA = 50_000
MIN_DOLLAR_VOL_US = 2_000_000.0
MIN_SAR_VOL_SA = 500_000.0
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


def fetch_candles_and_mtf(yf_symbol: str):
    """Fetch intraday (15m/5d) with daily (3mo/1d) fallback + MTF (15m vs 1h) alignment."""
    candles = []
    timeframe = "15m"
    mtf_bias = "MIXED"
    try:
        df_intra = yf.download(yf_symbol, period="5d", interval="15m", progress=False, auto_adjust=True)
        if df_intra is not None and not df_intra.empty and len(df_intra) >= 20:
            if isinstance(df_intra.columns, pd.MultiIndex):
                df_intra.columns = df_intra.columns.get_level_values(0)
            close_15 = df_intra["Close"].dropna()
            ema_15 = close_15.ewm(span=21, adjust=False).mean()
            bias_15 = 1 if float(close_15.iloc[-1]) > float(ema_15.iloc[-1]) else -1

            df_1h = df_intra["Close"].resample("1h").last().dropna()
            if len(df_1h) >= 22:
                ema_1h = df_1h.ewm(span=21, adjust=False).mean()
                bias_1h = 1 if float(df_1h.iloc[-1]) > float(ema_1h.iloc[-1]) else -1
                if bias_15 == 1 and bias_1h == 1:
                    mtf_bias = "ALIGNED_BULL"
                elif bias_15 == -1 and bias_1h == -1:
                    mtf_bias = "ALIGNED_BEAR"
                else:
                    mtf_bias = "MIXED"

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
            return timeframe, candles, mtf_bias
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
    return timeframe, candles, mtf_bias


def detect_strategies(close: pd.Series, high: pd.Series, low: pd.Series, vol: pd.Series, rvol: float, rsi: float, macd_hist: pd.Series):
    tags = []
    ema21 = close.ewm(span=21, adjust=False).mean()
    last_c = float(close.iloc[-1])
    last_e = float(ema21.iloc[-1])
    rng = max(float(high.iloc[-1]) - float(low.iloc[-1]), 1e-6)
    close_pos = (last_c - float(low.iloc[-1])) / rng

    if (
        float(low.iloc[-1]) <= last_e * 1.012
        and last_c > last_e
        and close_pos >= 0.55
        and rsi >= 55
        and float(low.iloc[-1]) >= float(low.iloc[-2]) * 0.99
    ):
        tags.append("ارتداد EMA21")

    prior_high = float(high.iloc[-5:-1].max()) if len(high) >= 6 else float(close.iloc[-2])
    if rvol >= 1.35 and close_pos >= 0.65 and last_c > prior_high:
        tags.append("اختراق VSA/SOS")

    if 52 <= rsi <= 78 and float(macd_hist.iloc[-1]) > 0 and float(macd_hist.iloc[-1]) >= float(macd_hist.iloc[-2]):
        tags.append("زخم ماكد+RSI")

    vol_trend = float(vol.iloc[-3:].mean()) / max(float(vol.iloc[-15:-3].mean()), 1.0)
    if vol_trend >= 1.25 and last_c > float(close.iloc[-6]) and last_c > last_e and close_pos >= 0.5:
        tags.append("تجميع سيولة")

    return tags or ["مراقبة عامة"]


def is_elite_priority(row):
    strats = row.get("strategies") or []
    return (
        "زخم ماكد+RSI" in strats
        and "اختراق VSA/SOS" in strats
        and float(row.get("rs_rank") or 0) >= 70
        and float(row.get("rvol") or 0) >= 1.5
        and 52 <= float(row.get("rsi") or 0) <= 72
    )


def analyze_symbol(symbol: str, market: str):
    try:
        df = yf.download(symbol, period="6mo", interval="1d", progress=False, auto_adjust=True)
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
        min_liq = MIN_DOLLAR_VOL_US if market == "US" else MIN_SAR_VOL_SA

        avg_turnover = avg_vol_20 * last_price
        is_filtered = False
        filter_reasons = []
        if last_price < min_p:
            is_filtered = True
            filter_reasons.append("سعر منخفض")
        if avg_vol_20 < min_v:
            is_filtered = True
            filter_reasons.append("حجم منخفض")
        if avg_turnover < min_liq:
            is_filtered = True
            filter_reasons.append("سيولة منخفضة")

        rvol = last_vol / avg_vol_20 if avg_vol_20 > 0 else 0.0
        roc_5 = ((last_price / float(close.iloc[-6])) - 1.0) * 100.0
        roc_10 = ((last_price / float(close.iloc[-11])) - 1.0) * 100.0
        roc_20 = ((last_price / float(close.iloc[-21])) - 1.0) * 100.0
        weighted_roc = 0.5 * roc_5 + 0.3 * roc_10 + 0.2 * roc_20

        if abs(weighted_roc) > MAX_ABS_ROC_PCT:
            is_filtered = True
            filter_reasons.append("تذبذب حاد")

        rsi = float(compute_rsi(close).iloc[-1])
        macd, macd_sig, macd_hist = compute_macd(close)
        ema21_series = close.ewm(span=21, adjust=False).mean()
        ema50_series = close.ewm(span=50, adjust=False).mean()
        ema21 = float(ema21_series.iloc[-1])
        ema50 = float(ema50_series.iloc[-1])
        ema21_dist_pct = ((last_price - ema21) / ema21) * 100.0 if ema21 > 0 else 0.0

        rng = max(float(high.iloc[-1]) - float(low.iloc[-1]), 1e-6)
        upper_wick_ratio = (float(high.iloc[-1]) - max(last_price, float(df["Open"].reindex(close.index).ffill().iloc[-1]))) / rng
        wick_penalty = 8.0 if upper_wick_ratio > 0.45 else 0.0

        if last_price > ema21 and ema21 >= ema50 and float(macd_hist.iloc[-1]) > 0:
            trend = "BULL"
            regime_bonus = 18.0
        elif last_price >= ema21 * 0.985:
            trend = "WATCH"
            regime_bonus = 6.0
        else:
            trend = "BEAR"
            regime_bonus = -6.0

        strategies = detect_strategies(close, high, low, vol, rvol, rsi, macd_hist)
        tf, candles, mtf_bias = fetch_candles_and_mtf(symbol)

        micro_info = {
            "micro_scalp_active": False,
            "micro_scalp_setup": "NONE",
            "micro_vwap": None,
            "micro_rvol": 0.0,
            "micro_stop": None,
            "micro_tp1": None,
            "micro_tp2": None,
        }
        if compute_micro_scalp and candles:
            df_c = pd.DataFrame(candles)
            df_c.rename(columns={
                "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"
            }, inplace=True)
            df_c.index = pd.to_datetime(df_c["time"], unit="s", utc=True)
            micro_info = compute_micro_scalp(df_c, market=market)

        mtf_bonus = 6.0 if mtf_bias == "ALIGNED_BULL" else (-4.0 if mtf_bias == "ALIGNED_BEAR" else 0.0)
        high_priority = (
            micro_info.get("micro_scalp_active")
            or (
                mtf_bias == "ALIGNED_BULL"
                and rvol >= 1.2
                and ("اختراق VSA/SOS" in strategies or "تجميع سيولة" in strategies)
            )
        )

        liq_factor = min(np.log10(max(avg_turnover, 1.0)) - 5.0, 4.0)
        overext_penalty = max(ema21_dist_pct - 12.0, 0.0) * 0.8

        score = round(
            min(rvol, 6.0) * 14.0
            + max(liq_factor, 0.0) * 5.0
            + max(min(weighted_roc, 25.0), -10.0) * 1.4
            + regime_bonus
            + mtf_bonus
            + (len([t for t in strategies if t != "مراقبة عامة"]) * 4.5)
            - wick_penalty
            - overext_penalty,
            2,
        )

        if micro_info.get("micro_scalp_active"):
            if "مضاربة لحظية (Micro-Scalp)" not in strategies:
                strategies.insert(0, "مضاربة لحظية (Micro-Scalp)")
            score = round(score + 7.5, 2)

        code = symbol.replace(".SR", "") if market == "SA" else symbol
        ar_name = SA_NAMES.get(code, code) if market == "SA" else US_NAMES.get(code, code)

        os.makedirs("chart_data", exist_ok=True)
        with open(f"chart_data/{code}.json", "w", encoding="utf-8") as cf:
            json.dump(
                {"symbol": code, "name_ar": ar_name, "timeframe": tf, "mtf_bias": mtf_bias, "candles": candles},
                cf,
            )

        return {
            "symbol": code,
            "name_ar": ar_name,
            "yf_symbol": symbol,
            "market": market,
            "status": "FILTERED" if is_filtered else "ACTIVE",
            "filter_reasons": filter_reasons,
            "data_mode": "daily_plus_intraday",
            "price": round(last_price, 2),
            "change_pct": round(((last_price / float(close.iloc[-2])) - 1.0) * 100.0, 2),
            "rvol": round(rvol, 2),
            "avg_vol_20": int(avg_vol_20),
            "avg_turnover": round(avg_turnover, 0),
            "weighted_roc": round(weighted_roc, 2),
            "rsi": round(rsi, 1) if not np.isnan(rsi) else 50.0,
            "ema21": round(ema21, 2),
            "ema21_dist_pct": round(ema21_dist_pct, 2),
            "macd_hist": round(float(macd_hist.iloc[-1]), 4),
            "trend": trend,
            "mtf_bias": mtf_bias,
            "strategies": strategies,
            "micro_scalp": micro_info,
            "high_priority": bool(high_priority),
            "timeframe": tf,
            "scalp_liquidity_score": score,
        }
    except Exception:
        return None


def main():
    us_list, sa_list = load_watchlist()
    us_items = [r for s in us_list if (r := analyze_symbol(s, "US")) is not None]
    sa_items = [r for s in sa_list if (r := analyze_symbol(s, "SA")) is not None]

    us_items.sort(key=lambda x: (x["status"] == "ACTIVE", x["scalp_liquidity_score"]), reverse=True)
    sa_items.sort(key=lambda x: (x["status"] == "ACTIVE", x["scalp_liquidity_score"]), reverse=True)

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
