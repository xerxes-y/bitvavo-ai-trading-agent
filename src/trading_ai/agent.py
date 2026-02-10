from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from trading_ai.champion import (
    compute_candidate_score,
    load_champion_metadata,
    promote_candidate_artifacts,
    should_promote_candidate,
)


def _source_flags(args: argparse.Namespace) -> List[str]:
    if args.csv:
        return ["--csv", args.csv]
    return ["--market", args.market]


def _python_env(repo_root: Path) -> Dict[str, str]:
    env = os.environ.copy()
    src_path = str((repo_root / "src").resolve())
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_path if not existing else f"{src_path}{os.pathsep}{existing}"
    return env


def _run_module(repo_root: Path, module: str, args: List[str]) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print(f"[agent] running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=repo_root, env=_python_env(repo_root), check=True)


def _load_json(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"Expected JSON file missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_markdown(path: Path, report: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# AI Agent Report",
        "",
        f"- run_time_utc: {report['run_time_utc']}",
        f"- source: {report['source']}",
        f"- market: {report['market']}",
        f"- final_action: {report['final_action']}",
        f"- final_reason: {report['final_reason']}",
        "",
        "## Gates",
    ]
    for k, v in report["gates"].items():
        lines.append(f"- {k}: {v}")

    lines.extend(
        [
            "",
            "## Key Metrics",
            f"- train_test_auc: {report['metrics'].get('train_test_auc')}",
            f"- walkforward_oos_total_net_return: {report['metrics'].get('walkforward_oos_total_net_return')}",
            f"- backtest_total_pnl: {report['metrics'].get('backtest_total_pnl')}",
            f"- advice_expected_net_return_selected: {report['metrics'].get('advice_expected_net_return_selected')}",
            f"- advice_uncertainty_score: {report['metrics'].get('advice_uncertainty_score')}",
            f"- advice_conformal_blocked: {report['metrics'].get('advice_conformal_blocked')}",
            f"- advice_meta_trade_probability: {report['metrics'].get('advice_meta_trade_probability')}",
            f"- advice_drift_score: {report['metrics'].get('advice_drift_score')}",
            f"- advice_orderbook_imbalance: {report['metrics'].get('advice_orderbook_imbalance')}",
            f"- advice_flow_imbalance: {report['metrics'].get('advice_flow_imbalance')}",
            f"- advice_event_risk_score: {report['metrics'].get('advice_event_risk_score')}",
            f"- tuning_best_score: {report['metrics'].get('tuning_best_score')}",
            f"- candidate_score: {report['metrics'].get('candidate_score')}",
            "",
            "## Recommendation",
            f"- order_action: {report['recommendation'].get('order_action')}",
            f"- recommended_margin_eur: {report['recommendation'].get('recommended_margin_eur')}",
            f"- recommended_notional_eur: {report['recommendation'].get('recommended_notional_eur')}",
            f"- max_loss_if_stop_eur: {report['recommendation'].get('max_loss_if_stop_eur')}",
            "",
            "## Deployment",
            f"- champion_gate_enabled: {report.get('deployment', {}).get('champion_gate_enabled')}",
            f"- promoted: {report.get('deployment', {}).get('promoted')}",
            f"- reason: {report.get('deployment', {}).get('reason')}",
        ]
    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="All-in-one AI trading agent (train + evaluate + signal)")

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=str, help="Path to local OHLCV CSV")
    src.add_argument("--market", type=str, help="Bitvavo market, e.g. BTC-EUR")

    parser.add_argument("--interval", type=str, default="5m")
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--aux-intervals", type=str, default="1m,1h")

    parser.add_argument("--model-dir", type=str, default="models/agent")
    parser.add_argument("--walkforward-dir", type=str, default="models/agent_walkforward")
    parser.add_argument("--output-dir", type=str, default="outputs/agent")

    parser.add_argument("--horizon-bars", type=int, default=12)
    parser.add_argument("--label-method", choices=["fixed", "triple_barrier"], default="triple_barrier")
    parser.add_argument("--drop-threshold", type=float, default=0.003)
    parser.add_argument("--rise-threshold", type=float, default=0.003)
    parser.add_argument("--target-objective", choices=["direction", "pnl_utility"], default="pnl_utility")
    parser.add_argument("--utility-target-margin", type=float, default=0.0)
    parser.add_argument("--utility-borrow-rate-per-bar", type=float, default=0.0)
    parser.add_argument("--tb-take-profit", type=float, default=0.01)
    parser.add_argument("--tb-stop-loss", type=float, default=0.01)
    parser.add_argument("--multi-horizon-multipliers", type=str, default="1,2,4")
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--purge-bars", type=int, default=0)
    parser.add_argument("--embargo-bars", type=int, default=0)

    parser.add_argument("--dl-epochs", type=int, default=8)
    parser.add_argument("--dl-hidden", type=int, default=64)
    parser.add_argument("--dl-batch-size", type=int, default=128)
    parser.add_argument("--dl-lr", type=float, default=1e-3)
    parser.add_argument("--dl-patience", type=int, default=4)
    parser.add_argument("--tcn-channels", type=int, default=64)
    parser.add_argument("--tcn-dropout", type=float, default=0.2)
    parser.add_argument("--disable-model-diversity", action="store_true")

    parser.add_argument("--threshold-objective", choices=["f1", "pnl"], default="pnl")
    parser.add_argument("--threshold-fee-rate", type=float, default=0.001)
    parser.add_argument("--threshold-min-trades", type=int, default=20)
    parser.add_argument("--calibration-method", choices=["none", "isotonic"], default="isotonic")
    parser.add_argument("--conformal-alpha", type=float, default=0.10)
    parser.add_argument("--disable-conformal-gate", action="store_true")
    parser.add_argument("--disable-meta-stacker", action="store_true")
    parser.add_argument("--enable-regime-models", action="store_true")
    parser.add_argument("--regime-min-train-samples", type=int, default=250)
    parser.add_argument("--regime-min-val-samples", type=int, default=80)
    parser.add_argument("--regime-min-test-samples", type=int, default=80)

    parser.add_argument("--auto-tune", action="store_true")
    parser.add_argument("--tune-trials", type=int, default=12)
    parser.add_argument("--tune-random-seed", type=int, default=42)
    parser.add_argument("--tune-output-dir", type=str, default="models/agent_tune")
    parser.add_argument("--tune-seq-len-grid", type=str, default="32,48,64")
    parser.add_argument("--tune-tb-take-profit-grid", type=str, default="0.008,0.01,0.012")
    parser.add_argument("--tune-tb-stop-loss-grid", type=str, default="0.008,0.01,0.012")
    parser.add_argument("--tune-min-direction-separation-grid", type=str, default="0.04,0.05,0.06")
    parser.add_argument("--tune-min-horizon-consensus-grid", type=str, default="0.60,0.67,0.75")
    parser.add_argument("--tune-dl-hidden-grid", type=str, default="48,64")
    parser.add_argument("--tune-min-signals", type=int, default=15)

    parser.add_argument("--wf-limit", type=int, default=8000)
    parser.add_argument("--wf-train-size", type=int, default=3000)
    parser.add_argument("--wf-val-size", type=int, default=700)
    parser.add_argument("--wf-test-size", type=int, default=700)
    parser.add_argument("--wf-step-size", type=int, default=700)
    parser.add_argument("--wf-max-folds", type=int, default=6)
    parser.add_argument("--wf-expanding-train", action="store_true")
    parser.add_argument("--wf-dl-epochs", type=int, default=6)
    parser.add_argument("--wf-dl-patience", type=int, default=3)

    parser.add_argument("--initial-capital", type=float, default=10000.0)
    parser.add_argument("--position-size", type=float, default=0.25)
    parser.add_argument("--stop-loss", type=float, default=0.01)
    parser.add_argument("--take-profit", type=float, default=0.015)
    parser.add_argument("--max-hold-bars", type=int, default=18)
    parser.add_argument("--fee-rate", type=float, default=0.001)
    parser.add_argument("--slippage-rate", type=float, default=0.0003)
    parser.add_argument("--spread-rate", type=float, default=0.0002)
    parser.add_argument("--execution-mode", choices=["fixed", "dynamic"], default="dynamic")
    parser.add_argument("--vol-slippage-mult", type=float, default=2.0)
    parser.add_argument("--entry-latency-bars", type=int, default=1)
    parser.add_argument("--exit-latency-bars", type=int, default=1)
    parser.add_argument("--latency-vol-mult", type=float, default=1.5)
    parser.add_argument("--market-impact-rate", type=float, default=0.0008)
    parser.add_argument("--impact-exponent", type=float, default=1.2)
    parser.add_argument("--queue-penalty-rate", type=float, default=0.0002)
    parser.add_argument("--min-fill-ratio", type=float, default=0.25)
    parser.add_argument("--borrow-rate-per-bar", type=float, default=0.0)
    parser.add_argument("--max-notional-to-volume", type=float, default=0.05)
    parser.add_argument("--disable-dynamic-sizing", action="store_true")
    parser.add_argument("--min-position-size", type=float, default=0.10)
    parser.add_argument("--edge-scale-at-backtest", type=float, default=0.02)

    parser.add_argument("--account-balance", type=float, default=10000.0)
    parser.add_argument("--risk-per-trade", type=float, default=0.01)
    parser.add_argument("--leverage", type=float, default=2.0)
    parser.add_argument("--max-margin-fraction", type=float, default=0.30)
    parser.add_argument("--min-net-edge", type=float, default=0.0005)
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--max-uncertainty", type=float, default=0.45)
    parser.add_argument("--min-direction-separation", type=float, default=0.05)
    parser.add_argument("--regime-vol-window", type=int, default=48)
    parser.add_argument("--regime-trend-window", type=int, default=96)
    parser.add_argument("--min-horizon-consensus", type=float, default=0.67)
    parser.add_argument("--min-size-fraction", type=float, default=0.10)
    parser.add_argument("--disable-meta-filter", action="store_true")
    parser.add_argument("--meta-min-confidence", type=float, default=0.55)
    parser.add_argument("--execution-ledger-file", type=str, default="outputs/agent/execution_ledger.jsonl")
    parser.add_argument("--drift-threshold", type=float, default=0.55)
    parser.add_argument("--disable-return-models", action="store_true")
    parser.add_argument("--allow-trade-under-drift", action="store_true")
    parser.add_argument("--disable-microstructure-filter", action="store_true")
    parser.add_argument("--orderbook-depth", type=int, default=25)
    parser.add_argument("--trades-limit", type=int, default=120)
    parser.add_argument("--orderbook-imbalance-threshold", type=float, default=0.12)
    parser.add_argument("--flow-imbalance-threshold", type=float, default=0.08)
    parser.add_argument("--disable-event-filter", action="store_true")
    parser.add_argument("--event-provider", choices=["none", "tradingeconomics"], default="tradingeconomics")
    parser.add_argument("--event-api-key", type=str, default="guest:guest")
    parser.add_argument("--event-countries", type=str, default="United States,Euro Area")
    parser.add_argument("--event-importance-threshold", type=int, default=2)
    parser.add_argument("--event-block-before-minutes", type=int, default=90)
    parser.add_argument("--event-block-after-minutes", type=int, default=60)
    parser.add_argument("--event-block-threshold", type=float, default=0.85)
    parser.add_argument("--news-provider", choices=["none", "cryptocompare"], default="cryptocompare")
    parser.add_argument("--news-lookback-minutes", type=int, default=120)
    parser.add_argument("--news-block-threshold", type=float, default=0.85)
    parser.add_argument("--news-keywords", type=str, default=None)
    parser.add_argument("--event-timeout-sec", type=int, default=8)
    parser.add_argument("--allow-trade-under-event-risk", action="store_true")

    parser.add_argument("--gate-min-wf-oos-return", type=float, default=0.0)
    parser.add_argument("--gate-min-backtest-pnl", type=float, default=0.0)
    parser.add_argument("--enable-champion-gate", action="store_true")
    parser.add_argument("--champion-dir", type=str, default="models/champion")
    parser.add_argument("--champion-min-improvement", type=float, default=0.01)
    parser.add_argument("--run-monitor", action="store_true", help="Start periodic monitor after cycle")
    parser.add_argument("--monitor-poll-seconds", type=int, default=300)
    parser.add_argument(
        "--monitor-signal-mode",
        choices=["always", "change", "opportunity"],
        default="change",
    )
    parser.add_argument("--monitor-log-file", type=str, default="outputs/agent/signal_log.jsonl")
    parser.add_argument("--monitor-webhook-url", type=str, default=None)
    parser.add_argument("--monitor-max-runs", type=int, default=None)
    parser.add_argument("--monitor-auto-retrain", action="store_true")
    parser.add_argument("--monitor-drift-persist-runs", type=int, default=3)
    parser.add_argument("--monitor-retrain-cooldown-runs", type=int, default=24)
    parser.add_argument("--monitor-retrain-limit", type=int, default=5000)
    parser.add_argument("--monitor-retrain-dl-epochs", type=int, default=6)
    parser.add_argument("--monitor-retrain-dl-patience", type=int, default=3)
    parser.add_argument("--monitor-state-file", type=str, default="outputs/agent/monitor_state.json")
    parser.add_argument("--monitor-reset-state", action="store_true")
    parser.add_argument("--monitor-feedback-delay-runs", type=int, default=12)
    parser.add_argument("--monitor-feedback-history-size", type=int, default=500)
    parser.add_argument("--monitor-adaptive-thresholds", action="store_true")
    parser.add_argument("--monitor-adaptive-window-trades", type=int, default=60)
    parser.add_argument("--monitor-adaptive-min-trades", type=int, default=12)
    parser.add_argument("--monitor-adaptive-step", type=float, default=0.01)
    parser.add_argument("--monitor-adaptive-max-shift", type=float, default=0.08)
    parser.add_argument("--monitor-adaptive-target-win-rate", type=float, default=0.53)
    parser.add_argument("--monitor-adaptive-target-net-return", type=float, default=0.0005)
    parser.add_argument("--monitor-risk-governor", action="store_true")
    parser.add_argument("--monitor-max-rolling-drawdown", type=float, default=0.10)
    parser.add_argument("--monitor-max-consecutive-losses", type=int, default=4)
    parser.add_argument("--monitor-cooldown-runs", type=int, default=6)

    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.tcn_channels <= 0:
        raise ValueError("--tcn-channels must be > 0")
    if not (0.0 <= args.tcn_dropout < 1.0):
        raise ValueError("--tcn-dropout must be in [0,1)")
    if args.champion_min_improvement < 0:
        raise ValueError("--champion-min-improvement must be >= 0")
    repo_root = Path(__file__).resolve().parents[2]

    model_dir = Path(args.model_dir)
    walkforward_dir = Path(args.walkforward_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_flags = _source_flags(args)
    tuning_info: Dict[str, object] = {}

    if args.auto_tune:
        tune_dir = Path(args.tune_output_dir)
        tune_args = [
            *source_flags,
            "--interval",
            args.interval,
            "--limit",
            str(args.wf_limit),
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
            "--seq-len-grid",
            str(args.tune_seq_len_grid),
            "--tb-take-profit-grid",
            str(args.tune_tb_take_profit_grid),
            "--tb-stop-loss-grid",
            str(args.tune_tb_stop_loss_grid),
            "--min-direction-separation-grid",
            str(args.tune_min_direction_separation_grid),
            "--min-horizon-consensus-grid",
            str(args.tune_min_horizon_consensus_grid),
            "--dl-hidden-grid",
            str(args.tune_dl_hidden_grid),
            "--trials",
            str(args.tune_trials),
            "--random-seed",
            str(args.tune_random_seed),
            "--train-size",
            str(args.wf_train_size),
            "--val-size",
            str(args.wf_val_size),
            "--test-size",
            str(args.wf_test_size),
            "--step-size",
            str(args.wf_step_size),
            "--max-folds",
            str(args.wf_max_folds),
            "--purge-bars",
            str(args.purge_bars),
            "--embargo-bars",
            str(args.embargo_bars),
            "--dl-epochs",
            str(args.wf_dl_epochs),
            "--dl-batch-size",
            str(args.dl_batch_size),
            "--dl-lr",
            str(args.dl_lr),
            "--dl-patience",
            str(args.wf_dl_patience),
            "--tcn-channels",
            str(args.tcn_channels),
            "--tcn-dropout",
            str(args.tcn_dropout),
            "--threshold-objective",
            args.threshold_objective,
            "--threshold-fee-rate",
            str(args.threshold_fee_rate),
            "--threshold-min-trades",
            str(args.threshold_min_trades),
            "--calibration-method",
            args.calibration_method,
            "--min-signals",
            str(args.tune_min_signals),
            "--output-dir",
            str(tune_dir),
        ]
        if args.wf_expanding_train:
            tune_args.append("--expanding-train")
        if args.disable_model_diversity:
            tune_args.append("--disable-model-diversity")
        _run_module(repo_root, "trading_ai.tune", tune_args)

        best_params_path = tune_dir / "best_params.json"
        tuning_payload = _load_json(best_params_path)
        best_params = tuning_payload.get("best_params", {})
        if not isinstance(best_params, dict):
            raise RuntimeError("Invalid tuning payload: best_params missing")

        args.seq_len = int(best_params.get("seq_len", args.seq_len))
        args.tb_take_profit = float(best_params.get("tb_take_profit", args.tb_take_profit))
        args.tb_stop_loss = float(best_params.get("tb_stop_loss", args.tb_stop_loss))
        args.min_direction_separation = float(
            best_params.get("min_direction_separation", args.min_direction_separation)
        )
        args.min_horizon_consensus = float(best_params.get("min_horizon_consensus", args.min_horizon_consensus))
        args.dl_hidden = int(best_params.get("dl_hidden", args.dl_hidden))

        tuning_info = {
            "enabled": True,
            "best_trial_id": tuning_payload.get("best_trial_id"),
            "best_score": tuning_payload.get("best_score"),
            "best_params": best_params,
            "artifact": str(best_params_path.resolve()),
        }

    train_args = [
        *source_flags,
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
        str(args.tb_take_profit),
        "--tb-stop-loss",
        str(args.tb_stop_loss),
        "--multi-horizon-multipliers",
        str(args.multi_horizon_multipliers),
        "--seq-len",
        str(args.seq_len),
        "--purge-bars",
        str(args.purge_bars),
        "--embargo-bars",
        str(args.embargo_bars),
        "--dl-epochs",
        str(args.dl_epochs),
        "--dl-hidden",
        str(args.dl_hidden),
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
        args.threshold_objective,
        "--threshold-fee-rate",
        str(args.threshold_fee_rate),
        "--threshold-min-trades",
        str(args.threshold_min_trades),
        "--calibration-method",
        args.calibration_method,
        "--conformal-alpha",
        str(args.conformal_alpha),
        "--regime-vol-window",
        str(args.regime_vol_window),
        "--regime-trend-window",
        str(args.regime_trend_window),
        "--regime-min-train-samples",
        str(args.regime_min_train_samples),
        "--regime-min-val-samples",
        str(args.regime_min_val_samples),
        "--regime-min-test-samples",
        str(args.regime_min_test_samples),
        "--meta-min-confidence",
        str(args.meta_min_confidence),
        "--execution-ledger",
        str(args.execution_ledger_file),
        "--drift-threshold",
        str(args.drift_threshold),
        "--output-dir",
        str(model_dir),
    ]
    if args.disable_meta_filter:
        train_args.append("--disable-meta-filter")
    if args.disable_conformal_gate:
        train_args.append("--disable-conformal-gate")
    if args.disable_meta_stacker:
        train_args.append("--disable-meta-stacker")
    if args.enable_regime_models:
        train_args.append("--enable-regime-models")
    if args.disable_model_diversity:
        train_args.append("--disable-model-diversity")
    if args.disable_return_models:
        train_args.append("--disable-return-models")
    _run_module(repo_root, "trading_ai.train", train_args)

    walkforward_args = [
        *source_flags,
        "--interval",
        args.interval,
        "--limit",
        str(args.wf_limit),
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
        str(args.tb_take_profit),
        "--tb-stop-loss",
        str(args.tb_stop_loss),
        "--multi-horizon-multipliers",
        str(args.multi_horizon_multipliers),
        "--seq-len",
        str(args.seq_len),
        "--purge-bars",
        str(args.purge_bars),
        "--embargo-bars",
        str(args.embargo_bars),
        "--train-size",
        str(args.wf_train_size),
        "--val-size",
        str(args.wf_val_size),
        "--test-size",
        str(args.wf_test_size),
        "--step-size",
        str(args.wf_step_size),
        "--max-folds",
        str(args.wf_max_folds),
        "--dl-epochs",
        str(args.wf_dl_epochs),
        "--dl-hidden",
        str(args.dl_hidden),
        "--dl-batch-size",
        str(args.dl_batch_size),
        "--dl-lr",
        str(args.dl_lr),
        "--dl-patience",
        str(args.wf_dl_patience),
        "--tcn-channels",
        str(args.tcn_channels),
        "--tcn-dropout",
        str(args.tcn_dropout),
        "--threshold-objective",
        args.threshold_objective,
        "--threshold-fee-rate",
        str(args.threshold_fee_rate),
        "--threshold-min-trades",
        str(args.threshold_min_trades),
        "--calibration-method",
        args.calibration_method,
        "--min-direction-separation",
        str(args.min_direction_separation),
        "--min-horizon-consensus",
        str(args.min_horizon_consensus),
        "--output-dir",
        str(walkforward_dir),
    ]
    if args.wf_expanding_train:
        walkforward_args.append("--expanding-train")
    if args.disable_model_diversity:
        walkforward_args.append("--disable-model-diversity")
    _run_module(repo_root, "trading_ai.walkforward", walkforward_args)

    train_config = _load_json(model_dir / "config.json")
    short_threshold = float(train_config.get("short", {}).get("enter_threshold", train_config["enter_threshold"]))
    long_threshold = float(
        train_config.get("long", {}).get("enter_threshold", max(0.05, min(0.95, 1.0 - short_threshold)))
    )

    backtest_summary_path = output_dir / "backtest_summary.json"
    backtest_args = [
        "--predictions",
        str(model_dir / "test_predictions.csv"),
        "--short-threshold",
        str(short_threshold),
        "--long-threshold",
        str(long_threshold),
        "--direction-mode",
        "both",
        "--stop-loss",
        str(args.stop_loss),
        "--take-profit",
        str(args.take_profit),
        "--max-hold-bars",
        str(args.max_hold_bars),
        "--fee-rate",
        str(args.fee_rate),
        "--slippage-rate",
        str(args.slippage_rate),
        "--spread-rate",
        str(args.spread_rate),
        "--execution-mode",
        str(args.execution_mode),
        "--vol-slippage-mult",
        str(args.vol_slippage_mult),
        "--entry-latency-bars",
        str(args.entry_latency_bars),
        "--exit-latency-bars",
        str(args.exit_latency_bars),
        "--latency-vol-mult",
        str(args.latency_vol_mult),
        "--market-impact-rate",
        str(args.market_impact_rate),
        "--impact-exponent",
        str(args.impact_exponent),
        "--queue-penalty-rate",
        str(args.queue_penalty_rate),
        "--min-fill-ratio",
        str(args.min_fill_ratio),
        "--borrow-rate-per-bar",
        str(args.borrow_rate_per_bar),
        "--max-notional-to-volume",
        str(args.max_notional_to_volume),
        "--min-position-size",
        str(args.min_position_size),
        "--edge-scale-at",
        str(args.edge_scale_at_backtest),
        "--meta-min-confidence",
        str(args.meta_min_confidence),
        "--initial-capital",
        str(args.initial_capital),
        "--position-size",
        str(args.position_size),
        "--output-trades",
        str(output_dir / "backtest_trades.csv"),
        "--output-equity",
        str(output_dir / "equity_curve.csv"),
        "--output-summary",
        str(backtest_summary_path),
    ]
    if args.disable_dynamic_sizing:
        backtest_args.append("--disable-dynamic-sizing")
    if args.disable_meta_filter:
        backtest_args.append("--disable-meta-filter")
    _run_module(repo_root, "trading_ai.backtest", backtest_args)

    advice_path = output_dir / "latest_advice.json"
    advice_args = [
        "--model-dir",
        str(model_dir),
        *source_flags,
        "--interval",
        args.interval,
        "--limit",
        "700",
        "--aux-intervals",
        str(args.aux_intervals),
        "--account-balance",
        str(args.account_balance),
        "--risk-per-trade",
        str(args.risk_per_trade),
        "--stop-loss",
        str(args.stop_loss),
        "--leverage",
        str(args.leverage),
        "--max-margin-fraction",
        str(args.max_margin_fraction),
        "--fee-rate",
        str(args.fee_rate),
        "--slippage-rate",
        str(args.slippage_rate),
        "--borrow-rate-per-bar",
        str(args.borrow_rate_per_bar),
        "--min-net-edge",
        str(args.min_net_edge),
        "--mc-samples",
        str(args.mc_samples),
        "--edge-scale-at",
        str(args.edge_scale_at_backtest),
        "--max-uncertainty",
        str(args.max_uncertainty),
        "--min-direction-separation",
        str(args.min_direction_separation),
        "--regime-vol-window",
        str(args.regime_vol_window),
        "--regime-trend-window",
        str(args.regime_trend_window),
        "--min-horizon-consensus",
        str(args.min_horizon_consensus),
        "--min-size-fraction",
        str(args.min_size_fraction),
        "--meta-min-confidence",
        str(args.meta_min_confidence),
        "--drift-threshold",
        str(args.drift_threshold),
        "--orderbook-depth",
        str(args.orderbook_depth),
        "--trades-limit",
        str(args.trades_limit),
        "--orderbook-imbalance-threshold",
        str(args.orderbook_imbalance_threshold),
        "--flow-imbalance-threshold",
        str(args.flow_imbalance_threshold),
        "--event-provider",
        str(args.event_provider),
        "--event-api-key",
        str(args.event_api_key),
        "--event-countries",
        str(args.event_countries),
        "--event-importance-threshold",
        str(args.event_importance_threshold),
        "--event-block-before-minutes",
        str(args.event_block_before_minutes),
        "--event-block-after-minutes",
        str(args.event_block_after_minutes),
        "--event-block-threshold",
        str(args.event_block_threshold),
        "--news-provider",
        str(args.news_provider),
        "--news-lookback-minutes",
        str(args.news_lookback_minutes),
        "--news-block-threshold",
        str(args.news_block_threshold),
        "--event-timeout-sec",
        str(args.event_timeout_sec),
        "--json",
        "--save-json",
        str(advice_path),
    ]
    if args.disable_meta_filter:
        advice_args.append("--disable-meta-filter")
    if args.disable_conformal_gate:
        advice_args.append("--disable-conformal-gate")
    if args.allow_trade_under_drift:
        advice_args.append("--allow-trade-under-drift")
    if args.disable_microstructure_filter:
        advice_args.append("--disable-microstructure-filter")
    if args.disable_event_filter:
        advice_args.append("--disable-event-filter")
    if args.allow_trade_under_event_risk:
        advice_args.append("--allow-trade-under-event-risk")
    if args.news_keywords:
        advice_args.extend(["--news-keywords", str(args.news_keywords)])
    _run_module(repo_root, "trading_ai.advice", advice_args)

    train_metrics = _load_json(model_dir / "metrics.json")
    walkforward_summary = _load_json(walkforward_dir / "walkforward_summary.json")
    backtest_summary = _load_json(backtest_summary_path)
    advice = _load_json(advice_path)

    gates = {
        "walkforward_oos_return_ok": walkforward_summary.get("oos_total_signal_net_return", -1e9)
        >= args.gate_min_wf_oos_return,
        "backtest_total_pnl_ok": backtest_summary.get("total_pnl", -1e9) >= args.gate_min_backtest_pnl,
        "advice_has_trade": advice.get("order_action") in {"buy", "sell"},
        "advice_edge_positive": advice.get("expected_net_return_selected", 0.0) > 0,
        "advice_uncertainty_ok": advice.get("uncertainty_score", 1.0) <= args.max_uncertainty,
        "advice_conformal_ok": not bool(advice.get("conformal_blocked", False)),
        "advice_meta_ok": bool(advice.get("meta_trade_allowed", True)),
        "advice_drift_ok": bool(args.allow_trade_under_drift) or (not bool(advice.get("drift_flag", False))),
        "advice_micro_ok": not bool(advice.get("microstructure_blocked", False)),
        "advice_event_ok": bool(args.allow_trade_under_event_risk) or (not bool(advice.get("event_blocked", False))),
    }

    all_gates_ok = all(gates.values())
    if all_gates_ok:
        final_action = advice.get("order_action", "hold")
        final_reason = advice.get("decision_reason", "all gates passed")
        recommended_margin = advice.get("recommended_margin_eur", 0.0)
        recommended_notional = advice.get("recommended_notional_eur", 0.0)
        max_loss_if_stop = advice.get("max_loss_if_stop_eur", 0.0)
    else:
        failed = [k for k, v in gates.items() if not v]
        final_action = "hold"
        final_reason = f"risk gates blocked trade: {', '.join(failed)}"
        recommended_margin = 0.0
        recommended_notional = 0.0
        max_loss_if_stop = 0.0

    score_summary = compute_candidate_score(
        walkforward_summary=walkforward_summary,
        backtest_summary=backtest_summary,
        advice=advice,
    )
    deployment: Dict[str, object] = {
        "champion_gate_enabled": bool(args.enable_champion_gate),
        "promoted": False,
        "candidate_score": float(score_summary.get("score", 0.0)),
        "champion_score": None,
        "reason": "champion gate disabled",
        "artifact": None,
    }
    if args.enable_champion_gate:
        champion_dir = Path(args.champion_dir)
        champion_meta = load_champion_metadata(champion_dir)
        champion_score = None
        if isinstance(champion_meta, dict):
            champion_score = champion_meta.get("score_summary", {}).get("score")
            if champion_score is not None:
                try:
                    champion_score = float(champion_score)
                except Exception:
                    champion_score = None
        promote = should_promote_candidate(
            candidate_score=float(score_summary.get("score", 0.0)),
            champion_score=champion_score,
            min_improvement=float(args.champion_min_improvement),
            gates_passed=bool(all_gates_ok),
        )
        deployment["champion_score"] = champion_score
        if promote:
            champion_payload = {
                "run_time_utc": datetime.now(timezone.utc).isoformat(),
                "score_summary": score_summary,
                "gates": gates,
                "walkforward_summary": walkforward_summary,
                "backtest_summary": backtest_summary,
                "advice": {
                    "action": advice.get("action"),
                    "order_action": advice.get("order_action"),
                    "decision_reason": advice.get("decision_reason"),
                    "expected_net_return_selected": advice.get("expected_net_return_selected"),
                },
                "source_model_dir": str(model_dir.resolve()),
            }
            artifact_path = promote_candidate_artifacts(
                model_dir=model_dir,
                champion_dir=champion_dir,
                metadata=champion_payload,
            )
            deployment["promoted"] = True
            deployment["artifact"] = str(artifact_path.resolve())
            deployment["reason"] = "candidate promoted to champion"
        else:
            if not all_gates_ok:
                deployment["reason"] = "candidate failed risk gates"
            elif champion_score is None:
                deployment["reason"] = "no champion score found and promotion blocked"
            else:
                deployment["reason"] = (
                    f"candidate score {float(score_summary.get('score', 0.0)):.6f} < "
                    f"champion score + min improvement "
                    f"{float(champion_score + args.champion_min_improvement):.6f}"
                )

    run_time_utc = datetime.now(timezone.utc).isoformat()
    report = {
        "run_time_utc": run_time_utc,
        "source": "csv" if args.csv else "market",
        "market": args.market,
        "final_action": final_action,
        "final_reason": final_reason,
        "gates": gates,
        "metrics": {
            "train_test_auc": train_metrics.get("test", {}).get("auc"),
            "train_test_auc_short": train_metrics.get("short", {}).get("test", {}).get("auc"),
            "train_test_auc_long": train_metrics.get("long", {}).get("test", {}).get("auc"),
            "walkforward_oos_total_net_return": walkforward_summary.get("oos_total_signal_net_return"),
            "walkforward_oos_signal_count": walkforward_summary.get("oos_signal_count"),
            "walkforward_oos_signal_long_count": walkforward_summary.get("oos_signal_long_count"),
            "walkforward_oos_signal_short_count": walkforward_summary.get("oos_signal_short_count"),
            "backtest_total_pnl": backtest_summary.get("total_pnl"),
            "backtest_net_profit_eur": backtest_summary.get("net_profit_eur"),
            "advice_expected_net_return_selected": advice.get("expected_net_return_selected"),
            "advice_short_probability": advice.get("short_probability"),
            "advice_long_probability": advice.get("long_probability"),
            "advice_uncertainty_score": advice.get("uncertainty_score"),
            "advice_conformal_blocked": advice.get("conformal_blocked"),
            "advice_meta_trade_probability": advice.get("meta_trade_probability"),
            "advice_drift_score": advice.get("drift_score"),
            "advice_drift_flag": advice.get("drift_flag"),
            "advice_orderbook_imbalance": advice.get("orderbook_imbalance"),
            "advice_flow_imbalance": advice.get("flow_imbalance"),
            "advice_event_risk_score": advice.get("event_risk_score"),
            "advice_next_event_name": advice.get("next_event_name"),
            "tuning_enabled": bool(tuning_info.get("enabled", False)),
            "tuning_best_score": tuning_info.get("best_score"),
            "candidate_score": score_summary.get("score"),
        },
        "recommendation": {
            "order_action": final_action,
            "recommended_margin_eur": recommended_margin,
            "recommended_notional_eur": recommended_notional,
            "max_loss_if_stop_eur": max_loss_if_stop,
        },
        "score_summary": score_summary,
        "deployment": deployment,
        "artifacts": {
            "train_config": str((model_dir / "config.json").resolve()),
            "train_metrics": str((model_dir / "metrics.json").resolve()),
            "walkforward_summary": str((walkforward_dir / "walkforward_summary.json").resolve()),
            "backtest_summary": str(backtest_summary_path.resolve()),
            "advice": str(advice_path.resolve()),
            "tuning_best_params": tuning_info.get("artifact"),
            "champion_metadata": deployment.get("artifact"),
        },
    }

    report_json_path = output_dir / "agent_report.json"
    report_md_path = output_dir / "agent_report.md"
    _write_json(report_json_path, report)
    _write_markdown(report_md_path, report)

    print("Agent cycle complete")
    print(f"final_action: {final_action}")
    print(f"final_reason: {final_reason}")
    print(f"saved: {report_json_path}, {report_md_path}")

    if args.run_monitor:
        monitor_args = [
            "--model-dir",
            str(model_dir),
            *source_flags,
            "--interval",
            args.interval,
            "--limit",
            "700",
            "--aux-intervals",
            str(args.aux_intervals),
            "--account-balance",
            str(args.account_balance),
            "--risk-per-trade",
            str(args.risk_per_trade),
            "--stop-loss",
            str(args.stop_loss),
            "--leverage",
            str(args.leverage),
            "--max-margin-fraction",
            str(args.max_margin_fraction),
            "--fee-rate",
            str(args.fee_rate),
            "--slippage-rate",
            str(args.slippage_rate),
            "--borrow-rate-per-bar",
            str(args.borrow_rate_per_bar),
            "--min-net-edge",
            str(args.min_net_edge),
            "--mc-samples",
            str(args.mc_samples),
            "--edge-scale-at",
            str(args.edge_scale_at_backtest),
            "--max-uncertainty",
            str(args.max_uncertainty),
            "--min-direction-separation",
            str(args.min_direction_separation),
            "--regime-vol-window",
            str(args.regime_vol_window),
            "--regime-trend-window",
            str(args.regime_trend_window),
            "--min-horizon-consensus",
            str(args.min_horizon_consensus),
            "--min-size-fraction",
            str(args.min_size_fraction),
            "--meta-min-confidence",
            str(args.meta_min_confidence),
            "--drift-threshold",
            str(args.drift_threshold),
            "--orderbook-depth",
            str(args.orderbook_depth),
            "--trades-limit",
            str(args.trades_limit),
            "--orderbook-imbalance-threshold",
            str(args.orderbook_imbalance_threshold),
            "--flow-imbalance-threshold",
            str(args.flow_imbalance_threshold),
            "--event-provider",
            str(args.event_provider),
            "--event-api-key",
            str(args.event_api_key),
            "--event-countries",
            str(args.event_countries),
            "--event-importance-threshold",
            str(args.event_importance_threshold),
            "--event-block-before-minutes",
            str(args.event_block_before_minutes),
            "--event-block-after-minutes",
            str(args.event_block_after_minutes),
            "--event-block-threshold",
            str(args.event_block_threshold),
            "--news-provider",
            str(args.news_provider),
            "--news-lookback-minutes",
            str(args.news_lookback_minutes),
            "--news-block-threshold",
            str(args.news_block_threshold),
            "--event-timeout-sec",
            str(args.event_timeout_sec),
            "--poll-seconds",
            str(args.monitor_poll_seconds),
            "--signal-mode",
            args.monitor_signal_mode,
            "--log-file",
            str(args.monitor_log_file),
            "--state-file",
            str(args.monitor_state_file),
            "--execution-ledger-file",
            str(args.execution_ledger_file),
            "--feedback-delay-runs",
            str(args.monitor_feedback_delay_runs),
            "--feedback-history-size",
            str(args.monitor_feedback_history_size),
            "--adaptive-window-trades",
            str(args.monitor_adaptive_window_trades),
            "--adaptive-min-trades",
            str(args.monitor_adaptive_min_trades),
            "--adaptive-step",
            str(args.monitor_adaptive_step),
            "--adaptive-max-shift",
            str(args.monitor_adaptive_max_shift),
            "--adaptive-target-win-rate",
            str(args.monitor_adaptive_target_win_rate),
            "--adaptive-target-net-return",
            str(args.monitor_adaptive_target_net_return),
            "--max-rolling-drawdown",
            str(args.monitor_max_rolling_drawdown),
            "--max-consecutive-losses",
            str(args.monitor_max_consecutive_losses),
            "--cooldown-runs",
            str(args.monitor_cooldown_runs),
        ]
        if args.disable_meta_filter:
            monitor_args.append("--disable-meta-filter")
        if args.disable_conformal_gate:
            monitor_args.append("--disable-conformal-gate")
        if args.allow_trade_under_drift:
            monitor_args.append("--allow-trade-under-drift")
        if args.disable_microstructure_filter:
            monitor_args.append("--disable-microstructure-filter")
        if args.disable_event_filter:
            monitor_args.append("--disable-event-filter")
        if args.allow_trade_under_event_risk:
            monitor_args.append("--allow-trade-under-event-risk")
        if args.news_keywords:
            monitor_args.extend(["--news-keywords", str(args.news_keywords)])
        if args.monitor_auto_retrain:
            monitor_args.append("--auto-retrain")
        if args.monitor_reset_state:
            monitor_args.append("--reset-state")
        if args.monitor_adaptive_thresholds:
            monitor_args.append("--adaptive-thresholds")
        if args.monitor_risk_governor:
            monitor_args.append("--risk-governor")
        monitor_args.extend(
            [
                "--drift-persist-runs",
                str(args.monitor_drift_persist_runs),
                "--retrain-cooldown-runs",
                str(args.monitor_retrain_cooldown_runs),
                "--retrain-limit",
                str(args.monitor_retrain_limit),
                "--retrain-dl-epochs",
                str(args.monitor_retrain_dl_epochs),
                "--retrain-dl-patience",
                str(args.monitor_retrain_dl_patience),
            ]
        )
        if args.monitor_webhook_url:
            monitor_args.extend(["--webhook-url", args.monitor_webhook_url])
        if args.monitor_max_runs is not None:
            monitor_args.extend(["--max-runs", str(args.monitor_max_runs)])
        _run_module(repo_root, "trading_ai.monitor", monitor_args)


if __name__ == "__main__":
    main()
