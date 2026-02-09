from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trading_ai.event_filter import compute_news_risk


class EventFilterTests(unittest.TestCase):
    def test_nlp_news_scoring_prefers_risky_headline(self) -> None:
        now = pd.Timestamp("2026-02-09T12:00:00Z")
        risky_item = {
            "published_on": int((now - pd.Timedelta(minutes=10)).timestamp()),
            "title": "Major exchange hack triggers liquidations",
            "body": "Users report losses and emergency withdrawals",
            "tags": "bitcoin, exchange",
            "categories": "Market",
        }
        benign_item = {
            "published_on": int((now - pd.Timedelta(minutes=10)).timestamp()),
            "title": "Bitcoin trades in a narrow range",
            "body": "Market remains calm with stable liquidity",
            "tags": "bitcoin",
            "categories": "Analysis",
        }

        risky = compute_news_risk(
            news_items=[risky_item],
            now_utc=now,
            lookback_minutes=120,
            block_threshold=0.8,
            keywords=["hack", "liquidation"],
        )
        benign = compute_news_risk(
            news_items=[benign_item],
            now_utc=now,
            lookback_minutes=120,
            block_threshold=0.8,
            keywords=["hack", "liquidation"],
        )
        self.assertGreater(float(risky["news_risk_score"]), float(benign["news_risk_score"]))
