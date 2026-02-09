from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd


def _to_levels(levels: Iterable) -> np.ndarray:
    out = []
    for lv in levels or []:
        if not isinstance(lv, (list, tuple)) or len(lv) < 2:
            continue
        p = pd.to_numeric(lv[0], errors="coerce")
        q = pd.to_numeric(lv[1], errors="coerce")
        if pd.isna(p) or pd.isna(q):
            continue
        p = float(p)
        q = float(q)
        if p <= 0 or q < 0:
            continue
        out.append((p, q))
    if not out:
        return np.empty((0, 2), dtype=float)
    return np.asarray(out, dtype=float)


def compute_order_book_features(book_payload: Dict) -> Dict[str, float]:
    bids = _to_levels(book_payload.get("bids"))
    asks = _to_levels(book_payload.get("asks"))

    if len(bids) == 0 or len(asks) == 0:
        return {
            "available": False,
            "best_bid": np.nan,
            "best_ask": np.nan,
            "mid_price": np.nan,
            "spread_rate": np.nan,
            "depth_bid_notional": np.nan,
            "depth_ask_notional": np.nan,
            "imbalance": 0.0,
            "top_size_imbalance": 0.0,
            "weighted_pressure": 0.0,
        }

    # Bitvavo returns descending bids / ascending asks.
    best_bid = float(np.max(bids[:, 0]))
    best_ask = float(np.min(asks[:, 0]))
    mid = 0.5 * (best_bid + best_ask) if (best_bid + best_ask) > 0 else np.nan
    spread_rate = float((best_ask - best_bid) / mid) if np.isfinite(mid) and mid > 0 else np.nan

    bid_notional = float(np.sum(bids[:, 0] * bids[:, 1]))
    ask_notional = float(np.sum(asks[:, 0] * asks[:, 1]))
    denom = bid_notional + ask_notional
    imbalance = float((bid_notional - ask_notional) / denom) if denom > 0 else 0.0

    top_bid_size = float(bids[0, 1])
    top_ask_size = float(asks[0, 1])
    top_denom = top_bid_size + top_ask_size
    top_size_imb = float((top_bid_size - top_ask_size) / top_denom) if top_denom > 0 else 0.0

    # Weighted pressure gives nearer levels higher influence.
    bid_dist = np.maximum(1e-8, np.abs((best_bid - bids[:, 0]) / max(1e-8, best_bid)))
    ask_dist = np.maximum(1e-8, np.abs((asks[:, 0] - best_ask) / max(1e-8, best_ask)))
    bid_w = 1.0 / (1.0 + bid_dist * 1000.0)
    ask_w = 1.0 / (1.0 + ask_dist * 1000.0)
    bid_press = float(np.sum((bids[:, 0] * bids[:, 1]) * bid_w))
    ask_press = float(np.sum((asks[:, 0] * asks[:, 1]) * ask_w))
    press_denom = bid_press + ask_press
    weighted_pressure = float((bid_press - ask_press) / press_denom) if press_denom > 0 else 0.0

    return {
        "available": True,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_price": float(mid),
        "spread_rate": spread_rate,
        "depth_bid_notional": bid_notional,
        "depth_ask_notional": ask_notional,
        "imbalance": imbalance,
        "top_size_imbalance": top_size_imb,
        "weighted_pressure": weighted_pressure,
    }


def compute_trade_flow_features(trades: pd.DataFrame) -> Dict[str, float]:
    if trades is None or len(trades) == 0:
        return {
            "available": False,
            "trade_count": 0.0,
            "buy_notional": 0.0,
            "sell_notional": 0.0,
            "flow_imbalance": 0.0,
            "signed_notional": 0.0,
            "avg_trade_notional": 0.0,
            "price_trend": 0.0,
        }

    df = trades.copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["price", "amount"])
    if len(df) == 0:
        return {
            "available": False,
            "trade_count": 0.0,
            "buy_notional": 0.0,
            "sell_notional": 0.0,
            "flow_imbalance": 0.0,
            "signed_notional": 0.0,
            "avg_trade_notional": 0.0,
            "price_trend": 0.0,
        }

    df["notional"] = df["price"] * df["amount"]

    side = df.get("side")
    if side is None or side.isna().all():
        # Tick-rule fallback when explicit side is unavailable.
        price_diff = df["price"].diff().fillna(0.0)
        side_sign = np.sign(price_diff)
        side_sign = side_sign.replace(0.0, method="ffill").fillna(0.0)
    else:
        side_str = side.astype(str).str.lower()
        side_sign = pd.Series(np.where(side_str == "buy", 1.0, np.where(side_str == "sell", -1.0, 0.0)), index=df.index)
        unresolved = side_sign == 0.0
        if unresolved.any():
            price_diff = df["price"].diff().fillna(0.0)
            fallback = np.sign(price_diff)
            fallback = fallback.replace(0.0, method="ffill").fillna(0.0)
            side_sign.loc[unresolved] = fallback.loc[unresolved]

    signed_notional = df["notional"] * side_sign
    buy_notional = float(np.sum(df.loc[side_sign > 0, "notional"]))
    sell_notional = float(np.sum(df.loc[side_sign < 0, "notional"]))
    denom = buy_notional + sell_notional
    flow_imbalance = float((buy_notional - sell_notional) / denom) if denom > 0 else 0.0

    # Short-term price trend proxy from last trades.
    p = df["price"].to_numpy(dtype=float)
    if len(p) >= 2 and p[0] > 0:
        price_trend = float((p[-1] / p[0]) - 1.0)
    else:
        price_trend = 0.0

    return {
        "available": True,
        "trade_count": float(len(df)),
        "buy_notional": buy_notional,
        "sell_notional": sell_notional,
        "flow_imbalance": flow_imbalance,
        "signed_notional": float(np.sum(signed_notional)),
        "avg_trade_notional": float(np.mean(df["notional"])) if len(df) else 0.0,
        "price_trend": price_trend,
    }
