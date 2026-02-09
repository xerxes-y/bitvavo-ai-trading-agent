from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def make_short_labels(
    df: pd.DataFrame,
    horizon_bars: int = 12,
    drop_threshold: float = 0.003,
) -> Tuple[pd.Series, pd.Series]:
    """Create a short label.

    target = 1 when forward return <= -drop_threshold, else 0.
    """
    if horizon_bars <= 0:
        raise ValueError("horizon_bars must be > 0")

    fwd_ret = df["close"].shift(-horizon_bars) / df["close"] - 1.0
    target = (fwd_ret <= -abs(drop_threshold)).astype(float)
    target[fwd_ret.isna()] = np.nan

    return target, fwd_ret


def make_long_labels(
    df: pd.DataFrame,
    horizon_bars: int = 12,
    rise_threshold: float = 0.003,
) -> Tuple[pd.Series, pd.Series]:
    """Create a long label.

    target = 1 when forward return >= rise_threshold, else 0.
    """
    if horizon_bars <= 0:
        raise ValueError("horizon_bars must be > 0")

    fwd_ret = df["close"].shift(-horizon_bars) / df["close"] - 1.0
    target = (fwd_ret >= abs(rise_threshold)).astype(float)
    target[fwd_ret.isna()] = np.nan

    return target, fwd_ret


def _triple_barrier_directional(
    df: pd.DataFrame,
    *,
    side: str,
    horizon_bars: int,
    take_profit: float,
    stop_loss: float,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    if side not in {"long", "short"}:
        raise ValueError("side must be 'long' or 'short'")
    if horizon_bars <= 0:
        raise ValueError("horizon_bars must be > 0")
    if take_profit <= 0 or stop_loss <= 0:
        raise ValueError("take_profit and stop_loss must be > 0")

    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    high = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)
    n = len(df)

    target = np.full(n, np.nan, dtype=float)
    fwd_ret = np.full(n, np.nan, dtype=float)
    realized_dir_ret = np.full(n, np.nan, dtype=float)

    direction = 1.0 if side == "long" else -1.0

    for i in range(n):
        entry = close[i]
        if not np.isfinite(entry) or entry <= 0:
            continue

        end_i = i + horizon_bars
        if end_i >= n:
            continue

        plain_fwd = close[end_i] / entry - 1.0
        fwd_ret[i] = plain_fwd

        up_barrier = entry * (1.0 + take_profit)
        down_barrier = entry * (1.0 - stop_loss)

        decided = False
        for j in range(i + 1, end_i + 1):
            hj = high[j]
            lj = low[j]
            if not np.isfinite(hj) or not np.isfinite(lj):
                continue

            if side == "long":
                hit_tp = hj >= up_barrier
                hit_sl = lj <= down_barrier
            else:
                hit_tp = lj <= (entry * (1.0 - take_profit))
                hit_sl = hj >= (entry * (1.0 + stop_loss))

            # Conservative assumption when both hit in one candle:
            # stop-loss first.
            if hit_sl:
                target[i] = 0.0
                realized_dir_ret[i] = -abs(stop_loss)
                decided = True
                break
            if hit_tp:
                target[i] = 1.0
                realized_dir_ret[i] = abs(take_profit)
                decided = True
                break

        if decided:
            continue

        directional_ret = direction * plain_fwd
        realized_dir_ret[i] = directional_ret
        target[i] = 1.0 if directional_ret > 0 else 0.0

    return pd.Series(target, index=df.index), pd.Series(fwd_ret, index=df.index), pd.Series(realized_dir_ret, index=df.index)


def make_short_labels_triple_barrier(
    df: pd.DataFrame,
    horizon_bars: int = 12,
    take_profit: float = 0.01,
    stop_loss: float = 0.01,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    return _triple_barrier_directional(
        df,
        side="short",
        horizon_bars=horizon_bars,
        take_profit=take_profit,
        stop_loss=stop_loss,
    )


def make_long_labels_triple_barrier(
    df: pd.DataFrame,
    horizon_bars: int = 12,
    take_profit: float = 0.01,
    stop_loss: float = 0.01,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    return _triple_barrier_directional(
        df,
        side="long",
        horizon_bars=horizon_bars,
        take_profit=take_profit,
        stop_loss=stop_loss,
    )
