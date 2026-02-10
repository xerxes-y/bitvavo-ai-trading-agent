from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def _parse_int_grid(raw: str) -> List[int]:
    vals: List[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        vals.append(int(token))
    if not vals:
        raise ValueError("empty integer grid")
    return sorted(set(vals))


def _parse_float_grid(raw: str) -> List[float]:
    vals: List[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        vals.append(float(token))
    if not vals:
        raise ValueError("empty float grid")
    return sorted(set(vals))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-tune trading hyperparameters via purged walk-forward")

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=str, help="Path to local OHLCV CSV")
    src.add_argument("--market", type=str, help="Bitvavo market, e.g. BTC-EUR")

    parser.add_argument("--interval", type=str, default="5m")
    parser.add_argument("--limit", type=int, default=8000)
    parser.add_argument("--aux-intervals", type=str, default="1m,1h")

    parser.add_argument("--horizon-bars", type=int, default=12)
    parser.add_argument("--label-method", choices=["fixed", "triple_barrier"], default="triple_barrier")
    parser.add_argument("--drop-threshold", type=float, default=0.003)
    parser.add_argument("--rise-threshold", type=float, default=0.003)
    parser.add_argument("--target-objective", choices=["direction", "pnl_utility"], default="pnl_utility")
    parser.add_argument("--utility-target-margin", type=float, default=0.0)
    parser.add_argument("--utility-borrow-rate-per-bar", type=float, default=0.0)

    parser.add_argument("--seq-len-grid", type=str, default="32,48,64")
    parser.add_argument("--tb-take-profit-grid", type=str, default="0.008,0.01,0.012")
    parser.add_argument("--tb-stop-loss-grid", type=str, default="0.008,0.01,0.012")
    parser.add_argument("--min-direction-separation-grid", type=str, default="0.04,0.05,0.06")
    parser.add_argument("--min-horizon-consensus-grid", type=str, default="0.60,0.67,0.75")
    parser.add_argument("--dl-hidden-grid", type=str, default="48,64")

    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--random-seed", type=int, default=42)

    parser.add_argument("--train-size", type=int, default=3000)
    parser.add_argument("--val-size", type=int, default=700)
    parser.add_argument("--test-size", type=int, default=700)
    parser.add_argument("--step-size", type=int, default=700)
    parser.add_argument("--max-folds", type=int, default=4)
    parser.add_argument("--expanding-train", action="store_true")
    parser.add_argument("--purge-bars", type=int, default=0)
    parser.add_argument("--embargo-bars", type=int, default=0)

    parser.add_argument("--dl-epochs", type=int, default=6)
    parser.add_argument("--dl-batch-size", type=int, default=128)
    parser.add_argument("--dl-lr", type=float, default=1e-3)
    parser.add_argument("--dl-patience", type=int, default=3)
    parser.add_argument("--tcn-channels", type=int, default=64)
    parser.add_argument("--tcn-dropout", type=float, default=0.2)
    parser.add_argument("--disable-model-diversity", action="store_true")

    parser.add_argument("--threshold-objective", choices=["f1", "pnl"], default="pnl")
    parser.add_argument("--threshold-fee-rate", type=float, default=0.001)
    parser.add_argument("--threshold-min-trades", type=int, default=20)
    parser.add_argument("--calibration-method", choices=["none", "isotonic"], default="isotonic")

    parser.add_argument("--min-signals", type=int, default=15)
    parser.add_argument("--score-weight-return", type=float, default=1.00)
    parser.add_argument("--score-weight-auc", type=float, default=0.04)
    parser.add_argument("--score-weight-drawdown", type=float, default=0.60)
    parser.add_argument("--score-weight-volatility", type=float, default=0.20)
    parser.add_argument("--score-weight-turnover", type=float, default=0.05)
    parser.add_argument("--score-weight-profit-factor", type=float, default=0.08)
    parser.add_argument("--score-weight-sharpe", type=float, default=0.04)
    parser.add_argument("--min-profit-factor", type=float, default=1.0)
    parser.add_argument("--max-drawdown", type=float, default=0.30)
    parser.add_argument("--penalty-insufficient-signals", type=float, default=0.005)
    parser.add_argument("--output-dir", type=str, default="models/tune")
    return parser.parse_args()


def _source_flags(args: argparse.Namespace) -> List[str]:
    if args.csv:
        return ["--csv", args.csv]
    return ["--market", args.market]


def _python_env() -> Dict[str, str]:
    env = os.environ.copy()
    src_dir = Path(__file__).resolve().parents[1]
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(src_dir) if not existing else f"{str(src_dir)}{os.pathsep}{existing}"
    return env


def _score_summary(summary: Dict[str, object], args: argparse.Namespace) -> float:
    total_ret = float(summary.get("oos_total_signal_net_return", 0.0) or 0.0)
    signal_count = int(summary.get("oos_signal_count", 0) or 0)
    auc_short = float(summary.get("mean_test_auc_short") or 0.5)
    auc_long = float(summary.get("mean_test_auc_long") or 0.5)

    max_drawdown = float(summary.get("oos_max_drawdown", 0.0) or 0.0)
    volatility = float(summary.get("oos_return_volatility", 0.0) or 0.0)
    turnover = float(summary.get("oos_turnover_ratio", 0.0) or 0.0)
    profit_factor = float(summary.get("oos_profit_factor", 0.0) or 0.0)
    sharpe = float(summary.get("oos_sharpe_proxy", 0.0) or 0.0)
    if math.isinf(profit_factor):
        profit_factor = 3.0

    auc_component = (auc_short - 0.5) + (auc_long - 0.5)
    pf_component = max(0.0, min(3.0, profit_factor)) / 3.0
    sharpe_component = math.tanh(sharpe / 4.0)

    score = 0.0
    score += float(args.score_weight_return) * total_ret
    score += float(args.score_weight_auc) * auc_component
    score += float(args.score_weight_profit_factor) * pf_component
    score += float(args.score_weight_sharpe) * sharpe_component
    score -= float(args.score_weight_drawdown) * max_drawdown
    score -= float(args.score_weight_volatility) * volatility
    score -= float(args.score_weight_turnover) * turnover

    if signal_count < int(args.min_signals):
        score -= float(args.penalty_insufficient_signals) * float(int(args.min_signals) - signal_count)
    if profit_factor < float(args.min_profit_factor):
        score -= 0.20 * float(args.min_profit_factor - profit_factor)
    if max_drawdown > float(args.max_drawdown):
        score -= 0.60 * float(max_drawdown - float(args.max_drawdown))

    return float(score)


def _trial_cmd(args: argparse.Namespace, trial_dir: Path, params: Dict[str, float]) -> List[str]:
    cmd: List[str] = [
        sys.executable,
        "-m",
        "trading_ai.walkforward",
        *_source_flags(args),
        "--interval",
        args.interval,
        "--limit",
        str(args.limit),
        "--aux-intervals",
        str(args.aux_intervals),
        "--horizon-bars",
        str(args.horizon_bars),
        "--label-method",
        str(args.label_method),
        "--target-objective",
        str(args.target_objective),
        "--utility-target-margin",
        str(args.utility_target_margin),
        "--utility-borrow-rate-per-bar",
        str(args.utility_borrow_rate_per_bar),
        "--drop-threshold",
        str(args.drop_threshold),
        "--rise-threshold",
        str(args.rise_threshold),
        "--tb-take-profit",
        str(params["tb_take_profit"]),
        "--tb-stop-loss",
        str(params["tb_stop_loss"]),
        "--seq-len",
        str(int(params["seq_len"])),
        "--train-size",
        str(args.train_size),
        "--val-size",
        str(args.val_size),
        "--test-size",
        str(args.test_size),
        "--step-size",
        str(args.step_size),
        "--max-folds",
        str(args.max_folds),
        "--purge-bars",
        str(args.purge_bars),
        "--embargo-bars",
        str(args.embargo_bars),
        "--dl-epochs",
        str(args.dl_epochs),
        "--dl-hidden",
        str(int(params["dl_hidden"])),
        "--dl-batch-size",
        str(args.dl_batch_size),
        "--dl-lr",
        str(args.dl_lr),
        "--dl-patience",
        str(args.dl_patience),
        "--tcn-channels",
        str(args.tcn_channels),
        "--tcn-dropout",
        str(args.tcn_dropout),
        "--threshold-objective",
        str(args.threshold_objective),
        "--threshold-fee-rate",
        str(args.threshold_fee_rate),
        "--threshold-min-trades",
        str(args.threshold_min_trades),
        "--calibration-method",
        str(args.calibration_method),
        "--min-direction-separation",
        str(params["min_direction_separation"]),
        "--min-horizon-consensus",
        str(params["min_horizon_consensus"]),
        "--output-dir",
        str(trial_dir),
    ]
    if args.expanding_train:
        cmd.append("--expanding-train")
    if args.disable_model_diversity:
        cmd.append("--disable-model-diversity")
    return cmd


def main() -> None:
    args = _parse_args()
    if args.trials <= 0:
        raise ValueError("--trials must be > 0")
    if args.purge_bars < 0 or args.embargo_bars < 0:
        raise ValueError("--purge-bars and --embargo-bars must be >= 0")
    if args.min_signals < 0:
        raise ValueError("--min-signals must be >= 0")
    if args.min_profit_factor < 0:
        raise ValueError("--min-profit-factor must be >= 0")
    if not (0 < args.max_drawdown < 1):
        raise ValueError("--max-drawdown must be in (0,1)")
    if args.tcn_channels <= 0:
        raise ValueError("--tcn-channels must be > 0")
    if not (0.0 <= args.tcn_dropout < 1.0):
        raise ValueError("--tcn-dropout must be in [0,1)")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seq_grid = _parse_int_grid(args.seq_len_grid)
    tp_grid = _parse_float_grid(args.tb_take_profit_grid)
    sl_grid = _parse_float_grid(args.tb_stop_loss_grid)
    sep_grid = _parse_float_grid(args.min_direction_separation_grid)
    consensus_grid = _parse_float_grid(args.min_horizon_consensus_grid)
    hidden_grid = _parse_int_grid(args.dl_hidden_grid)

    candidates: List[Dict[str, float]] = []
    for seq_len, tp, sl, sep, consensus, hidden in itertools.product(
        seq_grid,
        tp_grid,
        sl_grid,
        sep_grid,
        consensus_grid,
        hidden_grid,
    ):
        candidates.append(
            {
                "seq_len": float(seq_len),
                "tb_take_profit": float(tp),
                "tb_stop_loss": float(sl),
                "min_direction_separation": float(sep),
                "min_horizon_consensus": float(consensus),
                "dl_hidden": float(hidden),
            }
        )

    rng = random.Random(args.random_seed)
    rng.shuffle(candidates)
    candidates = candidates[: min(len(candidates), int(args.trials))]
    if not candidates:
        raise RuntimeError("no candidates generated")

    results: List[Dict[str, object]] = []
    best_result: Dict[str, object] | None = None

    for i, params in enumerate(candidates, start=1):
        trial_dir = output_dir / f"trial_{i:03d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        cmd = _trial_cmd(args, trial_dir, params)

        run_info: Dict[str, object] = {
            "trial_id": i,
            "params": params,
            "status": "error",
            "score": -1e9,
            "summary": {},
            "cmd": " ".join(cmd),
        }
        try:
            proc = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                env=_python_env(),
                cwd=str(Path(__file__).resolve().parents[2]),
            )
            summary_path = trial_dir / "walkforward_summary.json"
            if not summary_path.exists():
                raise FileNotFoundError(f"missing summary: {summary_path}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            score = _score_summary(summary, args)
            run_info.update(
                {
                    "status": "ok",
                    "score": float(score),
                    "summary": summary,
                    "stdout_tail": "\n".join(proc.stdout.splitlines()[-10:]),
                }
            )
        except Exception as exc:
            run_info["error"] = str(exc)

        results.append(run_info)
        if run_info["status"] == "ok":
            if best_result is None or float(run_info["score"]) > float(best_result["score"]):
                best_result = run_info

    summary_out: Dict[str, object] = {
        "trials_requested": int(args.trials),
        "trials_ran": int(len(results)),
        "best_trial_id": int(best_result["trial_id"]) if best_result else None,
        "results": results,
    }
    (output_dir / "tune_results.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

    if best_result is None:
        raise RuntimeError("all tuning trials failed; inspect tune_results.json")

    best_payload = {
        "best_trial_id": int(best_result["trial_id"]),
        "best_score": float(best_result["score"]),
        "best_params": best_result["params"],
        "best_summary": best_result["summary"],
    }
    best_path = output_dir / "best_params.json"
    best_path.write_text(json.dumps(best_payload, indent=2), encoding="utf-8")

    best = best_result["params"]
    print("Auto-tuning complete")
    print(f"best_trial: {best_result['trial_id']}")
    print(f"best_score: {best_result['score']:.6f}")
    print(
        "best_params: "
        f"seq_len={int(best['seq_len'])} "
        f"tb_take_profit={best['tb_take_profit']} "
        f"tb_stop_loss={best['tb_stop_loss']} "
        f"min_direction_separation={best['min_direction_separation']} "
        f"min_horizon_consensus={best['min_horizon_consensus']} "
        f"dl_hidden={int(best['dl_hidden'])}"
    )
    print(f"saved: {best_path}")


if __name__ == "__main__":
    main()
