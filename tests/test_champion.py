from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trading_ai.champion import compute_candidate_score, should_promote_candidate


class ChampionTests(unittest.TestCase):
    def test_candidate_score_rewards_better_returns(self) -> None:
        weak = compute_candidate_score(
            walkforward_summary={"oos_total_signal_net_return": 0.02, "oos_max_drawdown": 0.12, "oos_profit_factor": 1.1},
            backtest_summary={"total_pnl": 0.03, "max_drawdown": -0.10, "profit_factor": 1.2},
            advice={"expected_net_return_selected": 0.001},
        )
        strong = compute_candidate_score(
            walkforward_summary={"oos_total_signal_net_return": 0.08, "oos_max_drawdown": 0.08, "oos_profit_factor": 1.5},
            backtest_summary={"total_pnl": 0.10, "max_drawdown": -0.07, "profit_factor": 1.8},
            advice={"expected_net_return_selected": 0.003},
        )
        self.assertGreater(float(strong["score"]), float(weak["score"]))

    def test_promotion_requires_gates(self) -> None:
        self.assertFalse(
            should_promote_candidate(
                candidate_score=1.0,
                champion_score=0.5,
                min_improvement=0.1,
                gates_passed=False,
            )
        )
        self.assertTrue(
            should_promote_candidate(
                candidate_score=1.0,
                champion_score=0.5,
                min_improvement=0.1,
                gates_passed=True,
            )
        )
