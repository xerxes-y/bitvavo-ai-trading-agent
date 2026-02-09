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

    log_close = np.log(df["close"])
    df["ret_1"] = log_close.diff(1)
    df["ret_3"] = log_close.diff(3)
    df["ret_6"] = log_close.diff(6)

    df["hl_spread"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)
    df["co_spread"] = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)

    df["vol_10"] = df["ret_1"].rolling(10).std()
    df["vol_30"] = df["ret_1"].rolling(30).std()

    df["ema_12"] = df["close"].ewm(span=12, adjust=False).mean()
    df["ema_26"] = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["sma_20"] = df["close"].rolling(20).mean()
    df["sma_50"] = df["close"].rolling(50).mean()
    df["close_to_sma20"] = df["close"] / df["sma_20"].replace(0, np.nan) - 1
    df["close_to_sma50"] = df["close"] / df["sma_50"].replace(0, np.nan) - 1

    df["rsi_14"] = _rsi(df["close"], period=14)

    vol_mean = df["volume"].rolling(20).mean()
    vol_std = df["volume"].rolling(20).std()
    df["volume_z"] = (df["volume"] - vol_mean) / vol_std.replace(0, np.nan)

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

    feature_cols = [
        "ret_1",
        "ret_3",
        "ret_6",
        "hl_spread",
        "co_spread",
        "vol_10",
        "vol_30",
        "macd",
        "macd_signal",
        "macd_hist",
        "close_to_sma20",
        "close_to_sma50",
        "rsi_14",
        "volume_z",
        "log_dollar_volume",
        "close_location",
        "wick_imbalance",
        "signed_volume_trend",
        "close_to_vwap20",
        "obv_dev",
    ]

    return df, feature_cols
