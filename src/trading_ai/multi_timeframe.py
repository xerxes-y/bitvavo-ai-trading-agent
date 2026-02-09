from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from trading_ai.bitvavo import BitvavoClient, load_candles_csv
from trading_ai.features import build_features

_INTERVAL_RE = re.compile(r"^\s*(\d+)\s*([mhd])\s*$", re.IGNORECASE)


def interval_to_seconds(interval: str) -> int:
    match = _INTERVAL_RE.match(str(interval))
    if not match:
        raise ValueError(f"Unsupported interval format: {interval}")

    value = int(match.group(1))
    unit = match.group(2).lower()

    if value <= 0:
        raise ValueError("Interval value must be > 0")

    if unit == "m":
        return value * 60
    if unit == "h":
        return value * 3600
    if unit == "d":
        return value * 86400
    raise ValueError(f"Unsupported interval unit: {unit}")


def parse_aux_intervals(raw: Optional[str], base_interval: str) -> List[str]:
    if raw is None:
        return []

    out: List[str] = []
    base = str(base_interval).strip().lower()

    for token in str(raw).split(","):
        t = token.strip().lower()
        if not t:
            continue
        interval_to_seconds(t)
        if t == base:
            continue
        out.append(t)

    return sorted(set(out), key=interval_to_seconds)


def _pandas_resample_rule(interval: str) -> str:
    match = _INTERVAL_RE.match(str(interval))
    if not match:
        raise ValueError(f"Unsupported interval format: {interval}")
    value = int(match.group(1))
    unit = match.group(2).lower()
    if unit == "m":
        return f"{value}min"
    if unit == "h":
        return f"{value}h"
    if unit == "d":
        return f"{value}d"
    raise ValueError(f"Unsupported interval unit: {unit}")


def resample_candles(candles: pd.DataFrame, target_interval: str) -> pd.DataFrame:
    if candles.empty:
        return candles.copy()

    df = candles.copy()
    if "timestamp" not in df.columns:
        raise ValueError("Candles must include 'timestamp'")

    for col in ["open", "high", "low", "close", "volume"]:
        if col not in df.columns:
            raise ValueError(f"Candles must include '{col}'")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"]).sort_values("timestamp")
    if df.empty:
        return df

    rule = _pandas_resample_rule(target_interval)

    rs = (
        df.set_index("timestamp")
        .resample(rule, label="right", closed="right")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna()
        .reset_index()
    )
    return rs


def _target_limit_for_interval(
    *,
    base_limit: int,
    base_interval: str,
    target_interval: str,
    min_limit: int = 250,
    max_limit: int = 60000,
) -> int:
    base_secs = interval_to_seconds(base_interval)
    target_secs = interval_to_seconds(target_interval)
    span_secs = max(1, int(base_limit)) * base_secs

    target_limit = int(math.ceil(span_secs / target_secs)) + 50
    target_limit = max(min_limit, target_limit)
    target_limit = min(max_limit, target_limit)
    return int(target_limit)


def load_candle_frames(
    *,
    csv_path: Optional[str],
    market: Optional[str],
    base_interval: str,
    aux_intervals: Sequence[str],
    base_limit: int,
    client: Optional[BitvavoClient] = None,
) -> Dict[str, pd.DataFrame]:
    if not csv_path and not market:
        raise ValueError("Either csv_path or market must be provided")

    frames: Dict[str, pd.DataFrame] = {}
    base_interval_norm = str(base_interval).strip().lower()

    if csv_path:
        base_df = load_candles_csv(csv_path)
        frames[base_interval_norm] = base_df

        base_secs = interval_to_seconds(base_interval_norm)
        for tf in aux_intervals:
            tf_norm = str(tf).strip().lower()
            tf_secs = interval_to_seconds(tf_norm)
            if tf_secs < base_secs:
                # Cannot infer finer timeframe from coarser CSV candles.
                continue
            frames[tf_norm] = resample_candles(base_df, tf_norm)
        return frames

    bitvavo = client or BitvavoClient()

    frames[base_interval_norm] = bitvavo.get_candles(
        market=str(market),
        interval=base_interval_norm,
        limit=int(base_limit),
    )

    for tf in aux_intervals:
        tf_norm = str(tf).strip().lower()
        tf_limit = _target_limit_for_interval(
            base_limit=base_limit,
            base_interval=base_interval_norm,
            target_interval=tf_norm,
        )
        frames[tf_norm] = bitvavo.get_candles(
            market=str(market),
            interval=tf_norm,
            limit=tf_limit,
        )

    return frames


def build_multi_timeframe_features(
    candle_frames: Dict[str, pd.DataFrame],
    *,
    base_interval: str,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    base = str(base_interval).strip().lower()
    if base not in candle_frames:
        raise ValueError(f"Base interval '{base}' missing in candle_frames")

    base_df = candle_frames[base]
    base_feat, base_cols = build_features(base_df)
    out = base_feat.copy().sort_values("timestamp").reset_index(drop=True)

    feature_cols: List[str] = list(base_cols)
    aux_used: List[str] = []

    for tf in sorted([k for k in candle_frames.keys() if k != base], key=interval_to_seconds):
        aux_df = candle_frames[tf]
        if aux_df is None or len(aux_df) == 0:
            continue

        aux_feat, aux_cols = build_features(aux_df)
        aux_feat = aux_feat.sort_values("timestamp").reset_index(drop=True)
        if aux_feat.empty:
            continue

        prefix = f"tf_{tf}_"
        rename_map = {c: f"{prefix}{c}" for c in aux_cols}
        aux_keep = aux_feat[["timestamp", "close", *aux_cols]].rename(columns=rename_map).copy()
        aux_keep = aux_keep.rename(columns={"close": f"{prefix}close"})

        out = pd.merge_asof(
            out.sort_values("timestamp"),
            aux_keep.sort_values("timestamp"),
            on="timestamp",
            direction="backward",
        )

        ratio_col = f"{prefix}close_ratio"
        out[ratio_col] = out["close"] / out[f"{prefix}close"].replace(0, np.nan) - 1.0

        feature_cols.extend(rename_map.values())
        feature_cols.append(ratio_col)
        aux_used.append(tf)

    return out, feature_cols, aux_used
