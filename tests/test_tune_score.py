from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trading_ai.tune import _score_summary


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        min_signals=15,
        score_weight_return=1.0,
        score_weight_auc=0.04,
        score_weight_drawdown=0.6,
        score_weight_volatility=0.2,
        score_weight_turnover=0.05,
        score_weight_profit_factor=0.08,
        score_weight_sharpe=0.04,
        min_profit_factor=1.0,
        max_drawdown=0.30,
        penalty_insufficient_signals=0.005,
    )


class TuneScoreTests(unittest.TestCase):
    def test_risk_penalties_reduce_score(self) -> None:
        args = _args()
        safer = {
            "oos_total_signal_net_return": 0.05,
            "oos_signal_count": 30,
            "mean_test_auc_short": 0.57,
            "mean_test_auc_long": 0.56,
            "oos_max_drawdown": 0.08,
            "oos_return_volatility": 0.015,
            "oos_turnover_ratio": 0.08,
            "oos_profit_factor": 1.6,
            "oos_sharpe_proxy": 1.4,
        }
        riskier = dict(safer)
        riskier.update(
            {
                "oos_max_drawdown": 0.25,
                "oos_return_volatility": 0.05,
                "oos_turnover_ratio": 0.30,
                "oos_profit_factor": 0.9,
            }
        )
        self.assertGreater(_score_summary(safer, args), _score_summary(riskier, args))
