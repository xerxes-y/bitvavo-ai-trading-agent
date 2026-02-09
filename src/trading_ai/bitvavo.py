from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import requests


@dataclass
class BitvavoClient:
    base_url: str = "https://api.bitvavo.com/v2"
    timeout_sec: int = 15

    def _fetch_candles_once(
        self,
        market: str,
        interval: str,
        limit: int,
        start: Optional[int] = None,
        end: Optional[int] = None,
    ) -> list:
        params = {"interval": interval, "limit": int(limit)}
        if start is not None:
            params["start"] = int(start)
        if end is not None:
            params["end"] = int(end)

        url = f"{self.base_url}/{market}/candles"
        response = requests.get(url, params=params, timeout=self.timeout_sec)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError("Unexpected Bitvavo candle response format")
        return payload

    def get_candles(
        self,
        market: str,
        interval: str,
        limit: int = 1000,
        start: Optional[int] = None,
        end: Optional[int] = None,
    ) -> pd.DataFrame:
        """Fetch OHLCV candles from Bitvavo public API.

        Returns a DataFrame with columns:
        timestamp, open, high, low, close, volume
        """
        if limit <= 0:
            raise ValueError("limit must be > 0")

        max_chunk = 1000
        remaining = int(limit)
        cursor_end = int(end) if end is not None else None
        payload = []

        while remaining > 0:
            chunk = min(max_chunk, remaining)
            rows = self._fetch_candles_once(
                market=market,
                interval=interval,
                limit=chunk,
                start=start,
                end=cursor_end,
            )
            if not rows:
                break

            payload.extend(rows)
            remaining -= len(rows)

            oldest_ts = min(int(r[0]) for r in rows if len(r) >= 1)
            cursor_end = oldest_ts - 1

            if len(rows) < chunk:
                break
            if start is not None and oldest_ts <= int(start):
                break

        # Bitvavo typically returns [timestamp, open, high, low, close, volume]
        records = []
        for row in payload:
            if len(row) < 6:
                continue
            records.append(
                {
                    "timestamp": pd.to_datetime(int(row[0]), unit="ms", utc=True),
                    "open": float(row[1]),
                    "high": float(row[2]),
                    "low": float(row[3]),
                    "close": float(row[4]),
                    "volume": float(row[5]),
                }
            )

        if not records:
            raise ValueError("No candle data returned")

        df = pd.DataFrame(records).drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        if len(df) > limit:
            df = df.iloc[-limit:]
        df = df.reset_index(drop=True)
        return df

    def get_order_book(self, market: str, depth: int = 25) -> dict:
        params = {"depth": int(depth)}
        url = f"{self.base_url}/{market}/book"
        response = requests.get(url, params=params, timeout=self.timeout_sec)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Unexpected Bitvavo order book response format")
        return payload

    def get_trades(self, market: str, limit: int = 100) -> pd.DataFrame:
        params = {"limit": int(limit)}
        url = f"{self.base_url}/{market}/trades"
        response = requests.get(url, params=params, timeout=self.timeout_sec)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError("Unexpected Bitvavo trades response format")

        records = []
        for row in payload:
            if not isinstance(row, dict):
                continue

            price = pd.to_numeric(row.get("price"), errors="coerce")
            amount = pd.to_numeric(row.get("amount"), errors="coerce")
            if not pd.notna(price) or not pd.notna(amount):
                continue

            ts_raw = row.get("timestamp")
            if ts_raw is not None:
                try:
                    timestamp = pd.to_datetime(int(ts_raw), unit="ms", utc=True)
                except Exception:
                    timestamp = pd.NaT
            else:
                timestamp = pd.NaT

            side = row.get("side") or row.get("takerSide") or row.get("type")
            side = str(side).lower() if side is not None else None
            if side not in {"buy", "sell"}:
                side = None

            records.append(
                {
                    "timestamp": timestamp,
                    "price": float(price),
                    "amount": float(amount),
                    "side": side,
                }
            )

        if not records:
            return pd.DataFrame(columns=["timestamp", "price", "amount", "side"])

        out = pd.DataFrame(records).sort_values("timestamp", na_position="last").reset_index(drop=True)
        return out


def load_candles_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["timestamp", *numeric_cols]).sort_values("timestamp")
    return out.reset_index(drop=True)
