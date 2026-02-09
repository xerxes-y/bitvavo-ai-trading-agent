from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Dict, Optional


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        v = float(value)
        if math.isfinite(v):
            return v
        return default
    except Exception:
        return default


def compute_candidate_score(
    *,
    walkforward_summary: Dict[str, object],
    backtest_summary: Dict[str, object],
    advice: Dict[str, object],
) -> Dict[str, float]:
    wf_return = _safe_float(walkforward_summary.get("oos_total_signal_net_return"), 0.0)
    wf_drawdown = _safe_float(walkforward_summary.get("oos_max_drawdown"), 0.0)
    wf_profit_factor = _safe_float(walkforward_summary.get("oos_profit_factor"), 0.0)
    if math.isinf(wf_profit_factor):
        wf_profit_factor = 3.0

    bt_total = _safe_float(backtest_summary.get("total_pnl"), 0.0)
    bt_drawdown = abs(_safe_float(backtest_summary.get("max_drawdown"), 0.0))
    bt_profit_factor = _safe_float(backtest_summary.get("profit_factor"), 0.0)
    if math.isinf(bt_profit_factor):
        bt_profit_factor = 3.0

    expected_edge = _safe_float(advice.get("expected_net_return_selected"), 0.0)

    score = 0.0
    score += 1.00 * wf_return
    score += 0.55 * bt_total
    score += 0.15 * expected_edge
    score += 0.08 * (min(3.0, max(0.0, wf_profit_factor)) / 3.0)
    score += 0.08 * (min(3.0, max(0.0, bt_profit_factor)) / 3.0)
    score -= 0.45 * wf_drawdown
    score -= 0.35 * bt_drawdown

    return {
        "score": float(score),
        "wf_return": float(wf_return),
        "wf_drawdown": float(wf_drawdown),
        "wf_profit_factor": float(wf_profit_factor),
        "bt_total_pnl": float(bt_total),
        "bt_drawdown": float(bt_drawdown),
        "bt_profit_factor": float(bt_profit_factor),
        "advice_expected_edge": float(expected_edge),
    }


def load_champion_metadata(champion_dir: Path) -> Optional[Dict[str, object]]:
    path = champion_dir / "champion_metadata.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def should_promote_candidate(
    *,
    candidate_score: float,
    champion_score: Optional[float],
    min_improvement: float,
    gates_passed: bool,
) -> bool:
    if not gates_passed:
        return False
    if champion_score is None:
        return True
    return float(candidate_score) >= float(champion_score + min_improvement)


def promote_candidate_artifacts(
    *,
    model_dir: Path,
    champion_dir: Path,
    metadata: Dict[str, object],
) -> Path:
    champion_model_dir = champion_dir / "model"
    champion_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = champion_dir / "model_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    shutil.copytree(model_dir, tmp_dir)

    if champion_model_dir.exists():
        shutil.rmtree(champion_model_dir)
    tmp_dir.rename(champion_model_dir)

    meta_path = champion_dir / "champion_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return meta_path
