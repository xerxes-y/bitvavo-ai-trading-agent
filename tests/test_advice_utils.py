from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trading_ai.advice import _resolve_conformal_config, _stacker_feature_row


class AdviceUtilsTests(unittest.TestCase):
    def test_resolve_conformal_prefers_regime_quantiles(self) -> None:
        config = {
            "conformal": {
                "enabled": True,
                "alpha": 0.12,
                "short_quantile": 0.08,
                "long_quantile": 0.09,
            }
        }
        regime_cfg = {
            "conformal": {
                "short_quantile": 0.20,
            }
        }
        enabled, alpha, q_short, q_long = _resolve_conformal_config(config, regime_cfg)
        self.assertTrue(enabled)
        self.assertAlmostEqual(alpha, 0.12, places=8)
        self.assertAlmostEqual(q_short, 0.20, places=8)
        self.assertAlmostEqual(q_long, 0.09, places=8)

    def test_resolve_conformal_disables_when_quantiles_missing(self) -> None:
        config = {"conformal": {"enabled": True, "alpha": 0.10}}
        enabled, alpha, q_short, q_long = _resolve_conformal_config(config, {})
        self.assertFalse(enabled)
        self.assertAlmostEqual(alpha, 0.10, places=8)
        self.assertAlmostEqual(q_short, 0.0, places=8)
        self.assertAlmostEqual(q_long, 0.0, places=8)

    def test_stacker_feature_row_has_expected_shape(self) -> None:
        feature_cols = [
            "p_ml",
            "p_dl",
            "p_base",
            "p_ml_lr",
            "p_ml_tree",
            "p_dl_lstm",
            "p_dl_tcn",
            "gap_ml_tree",
            "gap_dl_tcn",
            "gap_base_ml",
            "gap_base_dl",
        ]
        row = _stacker_feature_row(
            p_ml=0.52,
            p_dl=0.48,
            p_base=0.50,
            p_ml_lr=0.51,
            p_ml_tree=0.53,
            p_dl_lstm=0.49,
            p_dl_tcn=0.47,
            feature_cols=feature_cols,
        )
        self.assertEqual(row.shape, (1, len(feature_cols)))
        self.assertTrue(np.isfinite(row).all())


if __name__ == "__main__":
    unittest.main()
