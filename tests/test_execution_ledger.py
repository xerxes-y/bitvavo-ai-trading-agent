from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trading_ai.execution_ledger import append_execution_rows, ledger_to_meta_dataset, read_execution_rows


class ExecutionLedgerTests(unittest.TestCase):
    def test_ledger_roundtrip_to_meta_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.jsonl"
            rows = [
                {
                    "action": "short",
                    "short_probability": 0.74,
                    "long_probability": 0.22,
                    "short_threshold": 0.60,
                    "long_threshold": 0.60,
                    "short_model_disagreement": 0.08,
                    "long_model_disagreement": 0.06,
                    "realized_net_return": 0.012,
                },
                {
                    "action": "long",
                    "short_probability": 0.20,
                    "long_probability": 0.71,
                    "short_threshold": 0.60,
                    "long_threshold": 0.60,
                    "short_model_disagreement": 0.07,
                    "long_model_disagreement": 0.04,
                    "realized_net_return": -0.004,
                },
            ]
            n = append_execution_rows(path, rows)
            self.assertEqual(n, 2)

            df = read_execution_rows(path)
            meta = ledger_to_meta_dataset(ledger_df=df, min_target_return=0.0)
            self.assertEqual(len(meta), 2)
            self.assertIn("meta_target", meta.columns)
            self.assertTrue(meta["meta_target"].isin([0, 1]).all())
