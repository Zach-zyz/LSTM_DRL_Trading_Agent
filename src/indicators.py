"""Feature engineering: price features, technical indicators, time features.

All computations are trailing-only (no centered windows, no future information).
Warm-up NaN rows are NOT dropped here — that happens once, centrally, in dataset.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, ROCIndicator
from ta.trend import EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

SESSION_HOURS_UTC = {
    "session_asia": (0, 8),
    "session_europe": (7, 16),
    "session_us": (12, 21),
}


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_return_1"] = np.log(out["close"] / out["close"].shift(1))
    out["candle_body"] = out["close"] - out["open"]
    out["upper_wick"] = out["high"] - out[["open", "close"]].max(axis=1)
    out["lower_wick"] = out[["open", "close"]].min(axis=1) - out["low"]
    out["hl_range"] = out["high"] - out["low"]

    sma_20 = out["close"].rolling(window=20).mean()
    out["dist_from_sma_20"] = (out["close"] - sma_20) / sma_20
    out["rolling_vol_20"] = out["log_return_1"].rolling(window=20).std()

    return out


def add_technical_indicators(df: pd.DataFrame, feat_cfg: dict) -> pd.DataFrame:
    out = df.copy()
    close, high, low = out["close"], out["high"], out["low"]

    rsi_cfg = feat_cfg["rsi"]
    out[f"rsi_{rsi_cfg['window']}"] = RSIIndicator(close=close, window=rsi_cfg["window"], fillna=False).rsi()

    for w in feat_cfg["sma"]["windows"]:
        out[f"sma_{w}"] = SMAIndicator(close=close, window=w, fillna=False).sma_indicator()

    for w in feat_cfg["ema"]["windows"]:
        out[f"ema_{w}"] = EMAIndicator(close=close, window=w, fillna=False).ema_indicator()

    macd_cfg = feat_cfg["macd"]
    macd = MACD(
        close=close,
        window_slow=macd_cfg["window_slow"],
        window_fast=macd_cfg["window_fast"],
        window_sign=macd_cfg["window_sign"],
        fillna=False,
    )
    out["macd"] = macd.macd()
    out["macd_signal"] = macd.macd_signal()
    out["macd_diff"] = macd.macd_diff()

    atr_cfg = feat_cfg["atr"]
    out[f"atr_{atr_cfg['window']}"] = AverageTrueRange(
        high=high, low=low, close=close, window=atr_cfg["window"], fillna=False
    ).average_true_range()

    bb_cfg = feat_cfg["bollinger"]
    bb = BollingerBands(close=close, window=bb_cfg["window"], window_dev=bb_cfg["window_dev"], fillna=False)
    bb_suffix = bb_cfg["window"]
    out[f"bb_mavg_{bb_suffix}"] = bb.bollinger_mavg()
    out[f"bb_hband_{bb_suffix}"] = bb.bollinger_hband()
    out[f"bb_lband_{bb_suffix}"] = bb.bollinger_lband()
    out[f"bb_wband_{bb_suffix}"] = bb.bollinger_wband()
    out[f"bb_pband_{bb_suffix}"] = bb.bollinger_pband()

    roc_cfg = feat_cfg["roc"]
    out[f"roc_{roc_cfg['window']}"] = ROCIndicator(close=close, window=roc_cfg["window"], fillna=False).roc()

    return out


def add_time_features(df: pd.DataFrame, tz: str = "UTC") -> pd.DataFrame:
    out = df.copy()
    ts_local = out["timestamp"].dt.tz_convert(tz) if tz != "UTC" else out["timestamp"]

    hour = ts_local.dt.hour + ts_local.dt.minute / 60.0
    dow = ts_local.dt.dayofweek

    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    hour_int = ts_local.dt.hour
    for name, (start, end) in SESSION_HOURS_UTC.items():
        out[name] = ((hour_int >= start) & (hour_int < end)).astype(int)

    return out


def build_feature_matrix(df: pd.DataFrame, cfg) -> pd.DataFrame:
    out = add_price_features(df)
    out = add_technical_indicators(out, cfg.features["indicators"])
    out = add_time_features(out, tz=cfg.timezone)
    return out
