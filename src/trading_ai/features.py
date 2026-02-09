from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(candles: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    df = candles.copy()

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")

    log_close = np.log(df["close"])
    df["ret_1"] = log_close.diff(1)
    df["ret_3"] = log_close.diff(3)
    df["ret_6"] = log_close.diff(6)
    df["ret_12"] = log_close.diff(12)
    df["ret_24"] = log_close.diff(24)

    df["hl_spread"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)
    df["co_spread"] = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)

    df["vol_10"] = df["ret_1"].rolling(10).std()
    df["vol_30"] = df["ret_1"].rolling(30).std()
    df["vol_ratio_10_30"] = df["vol_10"] / df["vol_30"].replace(0, np.nan)
    df["vol_of_vol_20"] = df["vol_10"].rolling(20).std()
    df["realized_skew_20"] = df["ret_1"].rolling(20).skew()
    df["realized_kurt_20"] = df["ret_1"].rolling(20).kurt()

    df["ema_12"] = df["close"].ewm(span=12, adjust=False).mean()
    df["ema_26"] = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["ema_spread_pct"] = df["ema_12"] / df["ema_26"].replace(0, np.nan) - 1.0

    df["sma_20"] = df["close"].rolling(20).mean()
    df["sma_50"] = df["close"].rolling(50).mean()
    df["close_to_sma20"] = df["close"] / df["sma_20"].replace(0, np.nan) - 1
    df["close_to_sma50"] = df["close"] / df["sma_50"].replace(0, np.nan) - 1
    df["trend_strength_20"] = df["sma_20"] / df["sma_50"].replace(0, np.nan) - 1

    df["rsi_14"] = _rsi(df["close"], period=14)

    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    df["atr_norm_14"] = df["atr_14"] / df["close"].replace(0, np.nan)

    bb_mid = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std()
    bb_up = bb_mid + 2.0 * bb_std
    bb_dn = bb_mid - 2.0 * bb_std
    df["bb_width_20"] = (bb_up - bb_dn) / bb_mid.replace(0, np.nan)
    df["bb_zscore_20"] = (df["close"] - bb_mid) / bb_std.replace(0, np.nan)

    roll_high = df["high"].rolling(20).max()
    roll_low = df["low"].rolling(20).min()
    df["range_compression_20"] = (roll_high - roll_low) / df["close"].replace(0, np.nan)

    vol_mean = df["volume"].rolling(20).mean()
    vol_std = df["volume"].rolling(20).std()
    df["volume_z"] = (df["volume"] - vol_mean) / vol_std.replace(0, np.nan)
    vol_ema_fast = df["volume"].ewm(span=8, adjust=False).mean()
    vol_ema_slow = df["volume"].ewm(span=34, adjust=False).mean()
    df["volume_trend_ema"] = vol_ema_fast / vol_ema_slow.replace(0, np.nan) - 1.0

    # Order-flow proxies from candles (useful when true tick/orderbook history is unavailable).
    df["dollar_volume"] = df["close"] * df["volume"]
    df["log_dollar_volume"] = np.log1p(df["dollar_volume"].clip(lower=0))

    spread = (df["high"] - df["low"]).replace(0, np.nan)
    df["close_location"] = (df["close"] - df["low"]) / spread
    df["wick_imbalance"] = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / spread

    direction = np.sign(df["close"] - df["open"])
    df["signed_volume"] = df["volume"] * direction
    sv_fast = df["signed_volume"].ewm(span=8, adjust=False).mean()
    sv_slow = df["signed_volume"].ewm(span=34, adjust=False).mean()
    df["signed_volume_trend"] = sv_fast - sv_slow

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vwap_num = (tp * df["volume"]).rolling(20).sum()
    vwap_den = df["volume"].rolling(20).sum().replace(0, np.nan)
    df["vwap_20"] = vwap_num / vwap_den
    df["close_to_vwap20"] = df["close"] / df["vwap_20"].replace(0, np.nan) - 1.0

    df["obv_step"] = np.sign(df["ret_1"].fillna(0.0)) * df["volume"]
    df["obv"] = df["obv_step"].cumsum()
    df["obv_ema"] = df["obv"].ewm(span=20, adjust=False).mean()
    df["obv_dev"] = df["obv"] - df["obv_ema"]

    hours = df["timestamp"].dt.hour.fillna(0).astype(float)
    dows = df["timestamp"].dt.dayofweek.fillna(0).astype(float)
    df["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * dows / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dows / 7.0)

    feature_cols = [
        "ret_1",
        "ret_3",
        "ret_6",
        "ret_12",
        "ret_24",
        "hl_spread",
        "co_spread",
        "vol_10",
        "vol_30",
        "vol_ratio_10_30",
        "vol_of_vol_20",
        "realized_skew_20",
        "realized_kurt_20",
        "macd",
        "macd_signal",
        "macd_hist",
        "ema_spread_pct",
        "close_to_sma20",
        "close_to_sma50",
        "trend_strength_20",
        "rsi_14",
        "atr_norm_14",
        "bb_width_20",
        "bb_zscore_20",
        "range_compression_20",
        "volume_z",
        "volume_trend_ema",
        "log_dollar_volume",
        "close_location",
        "wick_imbalance",
        "signed_volume_trend",
        "close_to_vwap20",
        "obv_dev",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
    ]

    return df, feature_cols
