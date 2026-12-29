"""
TURKI-v2 Alert: Micro-Scalp Flow Engine
- Independent stock liquidity & momentum analysis (RVOL + VWAP + BOS/Displacement + FVG Retest)
- No coupling to market benchmark indices (TASI / NASDAQ)
- Closed-candle evaluation only
"""
import numpy as np
import pandas as pd


def compute_micro_scalp(df_intra: pd.DataFrame, market: str = "SA") -> dict:
    """
    Computes Micro-Scalp Flow signal on intraday bars (1m/3m/5m/15m).
    Returns a dictionary ready to embed inside signals.json.
    """
    default_out = {
        "micro_scalp_active": False,
        "micro_scalp_setup": "NONE",
        "micro_vwap": None,
        "micro_rvol": 0.0,
        "micro_stop": None,
        "micro_tp1": None,
        "micro_tp2": None,
    }
    if df_intra is None or df_intra.empty or len(df_intra) < 25:
        return default_out

    df = df_intra.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].astype(float).dropna()
    if len(close) < 25:
        return default_out

    high = df["High"].reindex(close.index).ffill().astype(float)
    low = df["Low"].reindex(close.index).ffill().astype(float)
    open_s = df["Open"].reindex(close.index).ffill().astype(float)
    vol = df["Volume"].reindex(close.index).fillna(0.0).astype(float)

    idx = close.index
    if hasattr(idx, "date"):
        day_key = idx.date
        tp = (high + low + close) / 3.0
        cum_pv = (tp * vol).groupby(day_key).cumsum()
        cum_vol = vol.groupby(day_key).cumsum().replace(0.0, np.nan)
        vwap_s = (cum_pv / cum_vol).ffill()
    else:
        vwap_s = close.ewm(span=20, adjust=False).mean()

    ema21 = close.ewm(span=21, adjust=False).mean()
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    vol_ma20 = vol.rolling(20).mean().replace(0.0, np.nan)
    rvol_s = (vol / vol_ma20).fillna(0.0)

    rng = (high - low).clip(lower=1e-9)
    close_pos = (close - low) / rng
    upper_wick_ratio = (high - np.maximum(open_s, close)) / rng

    prior_high = high.shift(1).rolling(5).max()
    displacement = (close > prior_high) & ((close - open_s) >= 1.1 * atr14)
    bull_fvg = low > high.shift(2)

    min_rvol = 1.6 if market == "SA" else 1.5
    not_overextended = ((close - ema21) / ema21.replace(0.0, np.nan)).abs() <= 0.035
    clean_candle = (close_pos >= 0.65) & (upper_wick_ratio <= 0.35)

    breakout_ok = bool(
        (displacement & (rvol_s >= min_rvol) & clean_candle & (close > vwap_s) & not_overextended).iloc[-1]
    )
    retest_ok = bool(
        (bull_fvg.shift(1).fillna(False) & (low <= high.shift(2) * 1.003) & (close > vwap_s) & (rvol_s >= 1.25)).iloc[-1]
    )

    last_c = float(close.iloc[-1])
    last_atr = float(atr14.iloc[-1]) if not pd.isna(atr14.iloc[-1]) else 0.0
    struct_low = float(low.rolling(3).min().shift(1).iloc[-1]) if len(low) >= 4 else last_c * 0.985

    candidates = [v for v in (struct_low, last_c - 1.2 * last_atr if last_atr > 0 else None) if v is not None and v < last_c]
    stop_val = min(candidates) if candidates else last_c * 0.985
    risk_ps = max(last_c - stop_val, last_c * 0.004)
    tp1_val = last_c + risk_ps
    tp2_val = last_c + 2.0 * risk_ps

    setup = "BOS_VWAP" if breakout_ok else ("FVG_RETEST" if retest_ok else "NONE")
    active = (breakout_ok or retest_ok) and (stop_val < last_c) and (tp2_val > tp1_val > last_c)

    if not active:
        setup = "NONE"

    return {
        "micro_scalp_active": active,
        "micro_scalp_setup": setup,
        "micro_vwap": round(float(vwap_s.iloc[-1]), 2) if not pd.isna(vwap_s.iloc[-1]) else None,
        "micro_rvol": round(float(rvol_s.iloc[-1]), 2),
        "micro_stop": round(stop_val, 2),
        "micro_tp1": round(tp1_val, 2),
        "micro_tp2": round(tp2_val, 2),
    }
