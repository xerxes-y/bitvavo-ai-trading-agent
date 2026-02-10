from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Dict, List, Optional

import requests

from trading_ai.advice import build_advice
from trading_ai.execution_ledger import append_execution_rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run periodic buy/sell/hold signal monitor")

    parser.add_argument("--model-dir", type=str, default="models")

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=str, help="Path to local OHLCV CSV")
    src.add_argument("--market", type=str, help="Bitvavo market, e.g. BTC-EUR")

    parser.add_argument("--interval", type=str, default="5m")
    parser.add_argument("--limit", type=int, default=700)
    parser.add_argument("--aux-intervals", type=str, default=None)

    parser.add_argument("--short-threshold", type=float, default=None)
    parser.add_argument("--long-threshold", type=float, default=None)

    parser.add_argument("--account-balance", type=float, default=10000.0)
    parser.add_argument("--risk-per-trade", type=float, default=0.01)
    parser.add_argument("--stop-loss", type=float, default=0.01)
    parser.add_argument("--leverage", type=float, default=1.0)
    parser.add_argument("--max-margin-fraction", type=float, default=0.30)

    parser.add_argument("--fee-rate", type=float, default=0.001)
    parser.add_argument("--slippage-rate", type=float, default=0.0003)
    parser.add_argument("--borrow-rate-per-bar", type=float, default=0.0)
    parser.add_argument("--expected-hold-bars", type=int, default=None)
    parser.add_argument("--min-net-edge", type=float, default=0.0005)
    parser.add_argument("--edge-scale-at", type=float, default=0.01)
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--max-uncertainty", type=float, default=0.45)
    parser.add_argument("--min-direction-separation", type=float, default=0.05)
    parser.add_argument("--regime-vol-window", type=int, default=48)
    parser.add_argument("--regime-trend-window", type=int, default=96)
    parser.add_argument("--min-horizon-consensus", type=float, default=0.67)
    parser.add_argument("--min-size-fraction", type=float, default=0.10)
    parser.add_argument("--disable-meta-filter", action="store_true")
    parser.add_argument("--disable-conformal-gate", action="store_true")
    parser.add_argument("--meta-min-confidence", type=float, default=None)
    parser.add_argument("--drift-threshold", type=float, default=None)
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

    parser.add_argument("--calibration-csv", type=str, default=None)

    parser.add_argument("--auto-retrain", action="store_true")
    parser.add_argument("--drift-persist-runs", type=int, default=3)
    parser.add_argument("--retrain-cooldown-runs", type=int, default=24)
    parser.add_argument("--retrain-limit", type=int, default=5000)
    parser.add_argument("--retrain-dl-epochs", type=int, default=6)
    parser.add_argument("--retrain-dl-patience", type=int, default=3)

    parser.add_argument("--poll-seconds", type=int, default=300, help="How often to check for a new signal")
    parser.add_argument(
        "--signal-mode",
        choices=["always", "change", "opportunity"],
        default="change",
        help="Signal frequency mode",
    )
    parser.add_argument("--log-file", type=str, default="outputs/signal_log.jsonl")
    parser.add_argument("--webhook-url", type=str, default=None)
    parser.add_argument("--webhook-timeout", type=int, default=10)
    parser.add_argument("--max-runs", type=int, default=None, help="Stop after N runs (for testing)")
    parser.add_argument("--state-file", type=str, default="outputs/monitor_state.json")
    parser.add_argument("--execution-ledger-file", type=str, default="outputs/agent/execution_ledger.jsonl")
    parser.add_argument("--reset-state", action="store_true")
    parser.add_argument("--feedback-delay-runs", type=int, default=12)
    parser.add_argument("--feedback-history-size", type=int, default=500)
    parser.add_argument("--adaptive-thresholds", action="store_true")
    parser.add_argument("--adaptive-window-trades", type=int, default=60)
    parser.add_argument("--adaptive-min-trades", type=int, default=12)
    parser.add_argument("--adaptive-step", type=float, default=0.01)
    parser.add_argument("--adaptive-max-shift", type=float, default=0.08)
    parser.add_argument("--adaptive-target-win-rate", type=float, default=0.53)
    parser.add_argument("--adaptive-target-net-return", type=float, default=0.0005)
    parser.add_argument("--risk-governor", action="store_true")
    parser.add_argument("--max-rolling-drawdown", type=float, default=0.10)
    parser.add_argument("--max-consecutive-losses", type=int, default=4)
    parser.add_argument("--cooldown-runs", type=int, default=6)

    return parser.parse_args()


def _to_advice_namespace(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        model_dir=args.model_dir,
        csv=args.csv,
        market=args.market,
        interval=args.interval,
        limit=args.limit,
        aux_intervals=args.aux_intervals,
        short_threshold=args.short_threshold,
        long_threshold=args.long_threshold,
        account_balance=args.account_balance,
        risk_per_trade=args.risk_per_trade,
        stop_loss=args.stop_loss,
        leverage=args.leverage,
        max_margin_fraction=args.max_margin_fraction,
        fee_rate=args.fee_rate,
        slippage_rate=args.slippage_rate,
        borrow_rate_per_bar=args.borrow_rate_per_bar,
        expected_hold_bars=args.expected_hold_bars,
        min_net_edge=args.min_net_edge,
        edge_scale_at=args.edge_scale_at,
        mc_samples=args.mc_samples,
        max_uncertainty=args.max_uncertainty,
        min_direction_separation=args.min_direction_separation,
        regime_vol_window=args.regime_vol_window,
        regime_trend_window=args.regime_trend_window,
        require_horizon_agreement=True,
        min_horizon_consensus=args.min_horizon_consensus,
        dynamic_sizing=True,
        min_size_fraction=args.min_size_fraction,
        disable_meta_filter=args.disable_meta_filter,
        disable_conformal_gate=args.disable_conformal_gate,
        meta_min_confidence=args.meta_min_confidence,
        drift_threshold=args.drift_threshold,
        allow_trade_under_drift=args.allow_trade_under_drift,
        disable_microstructure_filter=args.disable_microstructure_filter,
        orderbook_depth=args.orderbook_depth,
        trades_limit=args.trades_limit,
        orderbook_imbalance_threshold=args.orderbook_imbalance_threshold,
        flow_imbalance_threshold=args.flow_imbalance_threshold,
        disable_event_filter=args.disable_event_filter,
        event_provider=args.event_provider,
        event_api_key=args.event_api_key,
        event_countries=args.event_countries,
        event_importance_threshold=args.event_importance_threshold,
        event_block_before_minutes=args.event_block_before_minutes,
        event_block_after_minutes=args.event_block_after_minutes,
        event_block_threshold=args.event_block_threshold,
        news_provider=args.news_provider,
        news_lookback_minutes=args.news_lookback_minutes,
        news_block_threshold=args.news_block_threshold,
        news_keywords=args.news_keywords,
        event_timeout_sec=args.event_timeout_sec,
        allow_trade_under_event_risk=args.allow_trade_under_event_risk,
        calibration_csv=args.calibration_csv,
        json=False,
        save_json=None,
    )


def _should_emit(action: str, last_action: Optional[str], mode: str) -> bool:
    if mode == "always":
        return True

    if mode == "change":
        return last_action is None or action != last_action

    if mode == "opportunity":
        return action in {"long", "short"} and (last_action is None or action != last_action)

    return False


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")


def _send_webhook(webhook_url: str, payload: dict, timeout_sec: int) -> None:
    resp = requests.post(webhook_url, json=payload, timeout=timeout_sec)
    resp.raise_for_status()


def _print_signal(payload: dict, emitted: bool) -> None:
    tag = "SIGNAL" if emitted else "CHECK"
    print(
        f"[{tag}] {payload['run_time_utc']} action={payload['order_action']} "
        f"thr_s={payload.get('effective_short_threshold', 0.0):.3f} "
        f"thr_l={payload.get('effective_long_threshold', 0.0):.3f} "
        f"confidence={payload['confidence']:.3f} "
        f"uncertainty={payload.get('uncertainty_score', 0.0):.3f} "
        f"drift={payload.get('drift_score', 0.0):.3f} "
        f"event={payload.get('event_risk_score', 0.0):.3f} "
        f"dd={payload.get('paper_drawdown', 0.0):.3f} "
        f"risk_lock={payload.get('risk_lock_active', False)} "
        f"ob_imb={payload.get('orderbook_imbalance', 0.0):.3f} "
        f"flow_imb={payload.get('flow_imbalance', 0.0):.3f} "
        f"exp_net={payload['expected_net_return_selected']:.4%} "
        f"reason='{payload['decision_reason']}'"
    )
    if emitted:
        print(
            f"size: margin={payload['recommended_margin_eur']:.2f} EUR, "
            f"notional={payload['recommended_notional_eur']:.2f} EUR, "
            f"max_loss_if_stop={payload['max_loss_if_stop_eur']:.2f} EUR"
        )


def _source_flags(args: argparse.Namespace) -> List[str]:
    if args.csv:
        return ["--csv", args.csv]
    return ["--market", args.market]


def _load_existing_train_config(model_dir: Path) -> Dict:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        return {}
    try:
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _python_env_for_subprocess() -> Dict[str, str]:
    env = os.environ.copy()
    src_dir = Path(__file__).resolve().parents[1]
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(src_dir) if not existing else f"{str(src_dir)}{os.pathsep}{existing}"
    return env


def _clip(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _safe_float(x: object, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if isfinite(v) else default
    except Exception:
        return default


def _default_monitor_state() -> Dict[str, object]:
    return {
        "version": 1,
        "equity": 1.0,
        "equity_peak": 1.0,
        "max_drawdown": 0.0,
        "loss_streak": 0,
        "cooldown_remaining": 0,
        "risk_lock_reason": "",
        "short_threshold_shift": 0.0,
        "long_threshold_shift": 0.0,
        "pending_signals": [],
        "settled_signals": [],
    }


def _load_monitor_state(path: Path, *, reset: bool) -> Dict[str, object]:
    if reset or not path.exists():
        return _default_monitor_state()

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return _default_monitor_state()

    state = _default_monitor_state()
    if isinstance(payload, dict):
        state.update(payload)

    if not isinstance(state.get("pending_signals"), list):
        state["pending_signals"] = []
    if not isinstance(state.get("settled_signals"), list):
        state["settled_signals"] = []

    state["equity"] = max(1e-9, _safe_float(state.get("equity", 1.0), 1.0))
    state["equity_peak"] = max(state["equity"], _safe_float(state.get("equity_peak", state["equity"]), state["equity"]))
    state["max_drawdown"] = _clip(_safe_float(state.get("max_drawdown", 0.0), 0.0), 0.0, 1.0)
    state["loss_streak"] = max(0, int(_safe_float(state.get("loss_streak", 0), 0)))
    state["cooldown_remaining"] = max(0, int(_safe_float(state.get("cooldown_remaining", 0), 0)))
    state["short_threshold_shift"] = _clip(_safe_float(state.get("short_threshold_shift", 0.0), 0.0), -0.5, 0.5)
    state["long_threshold_shift"] = _clip(_safe_float(state.get("long_threshold_shift", 0.0), 0.0), -0.5, 0.5)
    state["risk_lock_reason"] = str(state.get("risk_lock_reason", ""))
    return state


def _save_monitor_state(path: Path, state: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _resolve_base_thresholds(args: argparse.Namespace) -> tuple[float, float]:
    cfg = _load_existing_train_config(Path(args.model_dir))
    cfg_short = _safe_float(cfg.get("short", {}).get("enter_threshold", cfg.get("enter_threshold", 0.6)), 0.6)
    cfg_long = _safe_float(cfg.get("long", {}).get("enter_threshold", 1.0 - cfg_short), 1.0 - cfg_short)

    short_base = _safe_float(args.short_threshold, cfg_short) if args.short_threshold is not None else cfg_short
    long_base = _safe_float(args.long_threshold, cfg_long) if args.long_threshold is not None else cfg_long

    short_base = _clip(short_base, 0.05, 0.95)
    long_base = _clip(long_base, 0.05, 0.95)
    return short_base, long_base


def _calc_realized_net_return(
    *,
    action: str,
    entry_price: float,
    exit_price: float,
    hold_runs: int,
    fee_rate: float,
    slippage_rate: float,
    borrow_rate_per_bar: float,
) -> float:
    if entry_price <= 0 or exit_price <= 0:
        return 0.0

    if action == "long":
        gross = (exit_price - entry_price) / entry_price
    elif action == "short":
        gross = (entry_price - exit_price) / entry_price
    else:
        return 0.0

    total_cost = 2.0 * (fee_rate + slippage_rate)
    if action == "short":
        total_cost += borrow_rate_per_bar * max(0, hold_runs)

    return float(gross - total_cost)


def _settle_feedback_signals(
    state: Dict[str, object],
    *,
    current_price: float,
    current_run: int,
    feedback_delay_runs: int,
    feedback_history_size: int,
    fee_rate: float,
    slippage_rate: float,
    borrow_rate_per_bar: float,
) -> List[Dict[str, object]]:
    pending = list(state.get("pending_signals", []))
    keep: List[Dict[str, object]] = []
    settled_now: List[Dict[str, object]] = []

    for sample in pending:
        action = str(sample.get("action", ""))
        entry_price = _safe_float(sample.get("entry_price"), 0.0)
        entry_run = int(_safe_float(sample.get("entry_run"), current_run))
        context = sample.get("context", {})
        if not isinstance(context, dict):
            context = {}
        hold_runs = max(0, current_run - entry_run)

        if hold_runs < feedback_delay_runs:
            keep.append(sample)
            continue

        net_return = _calc_realized_net_return(
            action=action,
            entry_price=entry_price,
            exit_price=current_price,
            hold_runs=hold_runs,
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
            borrow_rate_per_bar=borrow_rate_per_bar,
        )
        realized = {
            "action": action,
            "entry_run": int(entry_run),
            "exit_run": int(current_run),
            "hold_runs": int(hold_runs),
            "entry_price": float(entry_price),
            "exit_price": float(current_price),
            "net_return": float(net_return),
            "realized_net_return": float(net_return),
        }
        for key, value in context.items():
            if key in realized:
                continue
            realized[key] = value
        settled_now.append(realized)

        eq = max(1e-9, _safe_float(state.get("equity", 1.0), 1.0))
        eq *= max(1e-9, 1.0 + float(net_return))
        peak = max(eq, _safe_float(state.get("equity_peak", 1.0), 1.0))
        drawdown = 0.0 if peak <= 0 else max(0.0, 1.0 - (eq / peak))
        state["equity"] = float(eq)
        state["equity_peak"] = float(peak)
        state["max_drawdown"] = float(max(_safe_float(state.get("max_drawdown", 0.0), 0.0), drawdown))

        if net_return < 0:
            state["loss_streak"] = int(_safe_float(state.get("loss_streak", 0), 0)) + 1
        else:
            state["loss_streak"] = 0

    settled_hist = list(state.get("settled_signals", []))
    settled_hist.extend(settled_now)
    if feedback_history_size > 0 and len(settled_hist) > feedback_history_size:
        settled_hist = settled_hist[-feedback_history_size:]

    state["pending_signals"] = keep
    state["settled_signals"] = settled_hist
    return settled_now


def _record_signal_sample(
    state: Dict[str, object],
    *,
    action: str,
    price: float,
    run_idx: int,
    max_pending: int,
    context: Optional[Dict[str, object]] = None,
) -> None:
    if action not in {"long", "short"}:
        return
    if price <= 0:
        return

    pending = list(state.get("pending_signals", []))
    pending.append(
        {
            "action": action,
            "entry_price": float(price),
            "entry_run": int(run_idx),
            "context": dict(context or {}),
        }
    )
    if max_pending > 0 and len(pending) > max_pending:
        pending = pending[-max_pending:]
    state["pending_signals"] = pending


def _direction_stats(settled: List[Dict[str, object]], *, action: str, window: int) -> Dict[str, float]:
    selected = [s for s in settled if str(s.get("action")) == action]
    if window > 0:
        selected = selected[-window:]

    if not selected:
        return {"count": 0.0, "win_rate": 0.0, "avg_net_return": 0.0}

    returns = [_safe_float(s.get("net_return"), 0.0) for s in selected]
    wins = sum(1 for r in returns if r > 0)
    avg_ret = float(sum(returns) / len(returns))
    return {
        "count": float(len(returns)),
        "win_rate": float(wins / len(returns)),
        "avg_net_return": avg_ret,
    }


def _update_threshold_shift(
    *,
    current_shift: float,
    stats: Dict[str, float],
    min_trades: int,
    target_win_rate: float,
    target_net_return: float,
    step: float,
    max_shift: float,
) -> tuple[float, str]:
    count = int(stats.get("count", 0))
    win_rate = _safe_float(stats.get("win_rate"), 0.0)
    avg_net = _safe_float(stats.get("avg_net_return"), 0.0)

    if count < min_trades:
        return current_shift, "insufficient_samples"

    new_shift = current_shift
    reason = "unchanged"

    if win_rate < target_win_rate or avg_net < target_net_return:
        new_shift = min(max_shift, current_shift + step)
        reason = "tighten_thresholds"
    elif win_rate > (target_win_rate + 0.07) and avg_net > (target_net_return * 1.5):
        new_shift = max(-max_shift, current_shift - step)
        reason = "loosen_thresholds"

    return float(new_shift), reason


def _apply_risk_governor(
    state: Dict[str, object],
    *,
    max_rolling_drawdown: float,
    max_consecutive_losses: int,
    cooldown_runs: int,
) -> None:
    drawdown = 0.0
    peak = _safe_float(state.get("equity_peak", 1.0), 1.0)
    equity = _safe_float(state.get("equity", 1.0), 1.0)
    if peak > 0:
        drawdown = max(0.0, 1.0 - (equity / peak))

    loss_streak = int(_safe_float(state.get("loss_streak", 0), 0))
    reason = ""
    trigger = False

    if drawdown >= max_rolling_drawdown:
        trigger = True
        reason = f"rolling_drawdown {drawdown:.2%} >= {max_rolling_drawdown:.2%}"
    elif loss_streak >= max_consecutive_losses:
        trigger = True
        reason = f"loss_streak {loss_streak} >= {max_consecutive_losses}"

    if trigger:
        state["cooldown_remaining"] = max(int(_safe_float(state.get("cooldown_remaining", 0), 0)), int(cooldown_runs))
        state["risk_lock_reason"] = reason


def _trigger_retrain(args: argparse.Namespace) -> Dict[str, object]:
    model_dir = Path(args.model_dir)
    cfg = _load_existing_train_config(model_dir)

    horizon_bars = int(cfg.get("horizon_bars", 12))
    label_method = str(cfg.get("label_method", "triple_barrier"))
    drop_threshold = float(cfg.get("drop_threshold", 0.003))
    rise_threshold = float(cfg.get("rise_threshold", 0.003))
    tb_take_profit = float(cfg.get("tb_take_profit", 0.01))
    tb_stop_loss = float(cfg.get("tb_stop_loss", 0.01))
    seq_len = int(cfg.get("seq_len", 48))
    multi_h = cfg.get("multi_horizon_multipliers", [1, 2, 4])
    if isinstance(multi_h, list) and multi_h:
        multi_h_raw = ",".join(str(int(v)) for v in multi_h)
    else:
        multi_h_raw = "1,2,4"

    mtf_cfg = cfg.get("multi_timeframes", {}) if isinstance(cfg.get("multi_timeframes"), dict) else {}
    base_interval = str(mtf_cfg.get("base_interval", args.interval))
    aux_used = mtf_cfg.get("aux_intervals_used", [])
    if isinstance(aux_used, list):
        aux_raw_default = ",".join(str(v) for v in aux_used)
    else:
        aux_raw_default = str(aux_used or "")
    aux_raw = args.aux_intervals if args.aux_intervals is not None else aux_raw_default

    threshold_objective = str(cfg.get("threshold_objective", "pnl"))
    target_objective = str(cfg.get("target_objective", "pnl_utility"))
    utility_target_margin = float(cfg.get("utility_target_margin", 0.0))
    utility_borrow_rate_per_bar = float(cfg.get("utility_borrow_rate_per_bar", 0.0))
    threshold_fee_rate = float(cfg.get("threshold_fee_rate", args.fee_rate))
    calibration_method = str(cfg.get("calibration_method", "isotonic"))
    conformal_cfg = cfg.get("conformal", {}) if isinstance(cfg.get("conformal"), dict) else {}
    conformal_enabled_cfg = bool(conformal_cfg.get("enabled", True))
    conformal_alpha = float(conformal_cfg.get("alpha", 0.10))
    stacker_cfg = cfg.get("stacker", {}) if isinstance(cfg.get("stacker"), dict) else {}
    stacker_enabled_cfg = bool(stacker_cfg.get("enabled", True))
    model_div_cfg = cfg.get("model_diversity", {}) if isinstance(cfg.get("model_diversity"), dict) else {}
    diversity_enabled = bool(model_div_cfg.get("enabled", True))
    tcn_channels = int(model_div_cfg.get("tcn_channels", 64))
    tcn_dropout = float(model_div_cfg.get("tcn_dropout", 0.2))
    return_cfg = cfg.get("return_models", {}) if isinstance(cfg.get("return_models"), dict) else {}
    return_models_enabled = bool(return_cfg.get("enabled", True))
    split_cfg = cfg.get("split", {}) if isinstance(cfg.get("split"), dict) else {}
    purge_bars = int(split_cfg.get("purge_bars", 0))
    embargo_bars = int(split_cfg.get("embargo_bars", 0))
    regime_router_cfg = cfg.get("regime_router", {}) if isinstance(cfg.get("regime_router"), dict) else {}
    regime_enabled = bool(regime_router_cfg.get("enabled", False))
    regime_vol_window = int(regime_router_cfg.get("regime_vol_window", args.regime_vol_window))
    regime_trend_window = int(regime_router_cfg.get("regime_trend_window", args.regime_trend_window))

    cmd = [
        sys.executable,
        "-m",
        "trading_ai.train",
        *_source_flags(args),
        "--interval",
        base_interval,
        "--limit",
        str(args.retrain_limit),
        "--horizon-bars",
        str(horizon_bars),
        "--label-method",
        label_method,
        "--target-objective",
        target_objective,
        "--utility-target-margin",
        str(utility_target_margin),
        "--utility-borrow-rate-per-bar",
        str(utility_borrow_rate_per_bar),
        "--drop-threshold",
        str(drop_threshold),
        "--rise-threshold",
        str(rise_threshold),
        "--tb-take-profit",
        str(tb_take_profit),
        "--tb-stop-loss",
        str(tb_stop_loss),
        "--multi-horizon-multipliers",
        multi_h_raw,
        "--seq-len",
        str(seq_len),
        "--purge-bars",
        str(purge_bars),
        "--embargo-bars",
        str(embargo_bars),
        "--dl-epochs",
        str(args.retrain_dl_epochs),
        "--dl-patience",
        str(args.retrain_dl_patience),
        "--tcn-channels",
        str(tcn_channels),
        "--tcn-dropout",
        str(tcn_dropout),
        "--threshold-objective",
        threshold_objective,
        "--threshold-fee-rate",
        str(threshold_fee_rate),
        "--calibration-method",
        calibration_method,
        "--conformal-alpha",
        str(conformal_alpha),
        "--execution-ledger",
        str(args.execution_ledger_file),
        "--regime-vol-window",
        str(regime_vol_window),
        "--regime-trend-window",
        str(regime_trend_window),
        "--output-dir",
        str(model_dir),
    ]
    if aux_raw:
        cmd.extend(["--aux-intervals", aux_raw])
    if args.disable_meta_filter:
        cmd.append("--disable-meta-filter")
    if args.disable_conformal_gate or (not conformal_enabled_cfg):
        cmd.append("--disable-conformal-gate")
    if not stacker_enabled_cfg:
        cmd.append("--disable-meta-stacker")
    if not diversity_enabled:
        cmd.append("--disable-model-diversity")
    if not return_models_enabled:
        cmd.append("--disable-return-models")
    if args.meta_min_confidence is not None:
        cmd.extend(["--meta-min-confidence", str(args.meta_min_confidence)])
    if args.drift_threshold is not None:
        cmd.extend(["--drift-threshold", str(args.drift_threshold)])
    if regime_enabled:
        cmd.append("--enable-regime-models")

    subprocess.run(
        cmd,
        check=True,
        env=_python_env_for_subprocess(),
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    return {
        "status": "ok",
        "cmd": " ".join(cmd),
    }


def main() -> None:
    args = _parse_args()
    if args.poll_seconds <= 0:
        raise ValueError("--poll-seconds must be > 0")
    if args.max_runs is not None and args.max_runs <= 0:
        raise ValueError("--max-runs must be > 0")
    if args.drift_persist_runs <= 0:
        raise ValueError("--drift-persist-runs must be > 0")
    if args.retrain_cooldown_runs < 0:
        raise ValueError("--retrain-cooldown-runs must be >= 0")
    if args.feedback_delay_runs <= 0:
        raise ValueError("--feedback-delay-runs must be > 0")
    if args.feedback_history_size <= 0:
        raise ValueError("--feedback-history-size must be > 0")
    if args.adaptive_window_trades <= 0:
        raise ValueError("--adaptive-window-trades must be > 0")
    if args.adaptive_min_trades <= 0:
        raise ValueError("--adaptive-min-trades must be > 0")
    if args.adaptive_step < 0:
        raise ValueError("--adaptive-step must be >= 0")
    if args.adaptive_max_shift < 0:
        raise ValueError("--adaptive-max-shift must be >= 0")
    if not (0 < args.adaptive_target_win_rate < 1):
        raise ValueError("--adaptive-target-win-rate must be in (0, 1)")
    if args.max_consecutive_losses <= 0:
        raise ValueError("--max-consecutive-losses must be > 0")
    if args.cooldown_runs < 0:
        raise ValueError("--cooldown-runs must be >= 0")
    if not (0 < args.max_rolling_drawdown < 1):
        raise ValueError("--max-rolling-drawdown must be in (0, 1)")

    advice_args = _to_advice_namespace(args)
    log_path = Path(args.log_file)
    state_path = Path(args.state_file)
    state = _load_monitor_state(state_path, reset=bool(args.reset_state))
    base_short_threshold, base_long_threshold = _resolve_base_thresholds(args)

    last_action: Optional[str] = None
    drift_streak = 0
    last_retrain_run = -10**9
    runs = 0

    while True:
        runs += 1
        run_time_utc = datetime.now(timezone.utc).isoformat()

        if args.adaptive_thresholds:
            short_shift_used = _clip(
                _safe_float(state.get("short_threshold_shift", 0.0), 0.0),
                -args.adaptive_max_shift,
                args.adaptive_max_shift,
            )
            long_shift_used = _clip(
                _safe_float(state.get("long_threshold_shift", 0.0), 0.0),
                -args.adaptive_max_shift,
                args.adaptive_max_shift,
            )
        else:
            short_shift_used = 0.0
            long_shift_used = 0.0
        effective_short_thr = _clip(base_short_threshold + short_shift_used, 0.05, 0.95)
        effective_long_thr = _clip(base_long_threshold + long_shift_used, 0.05, 0.95)
        advice_args.short_threshold = effective_short_thr
        advice_args.long_threshold = effective_long_thr

        try:
            advice = build_advice(advice_args)
            payload = asdict(advice)
            payload["run_time_utc"] = run_time_utc
            payload["signal_mode"] = args.signal_mode
            payload["effective_short_threshold"] = float(effective_short_thr)
            payload["effective_long_threshold"] = float(effective_long_thr)
            payload["adaptive_short_shift_used"] = float(short_shift_used)
            payload["adaptive_long_shift_used"] = float(long_shift_used)

            current_price = _safe_float(payload.get("market_price"), 0.0)
            settled_now: List[Dict[str, object]] = []
            if current_price > 0:
                settled_now = _settle_feedback_signals(
                    state,
                    current_price=current_price,
                    current_run=runs,
                    feedback_delay_runs=int(args.feedback_delay_runs),
                    feedback_history_size=int(args.feedback_history_size),
                    fee_rate=float(args.fee_rate),
                    slippage_rate=float(args.slippage_rate),
                    borrow_rate_per_bar=float(args.borrow_rate_per_bar),
                )

            settled_hist = list(state.get("settled_signals", []))
            short_stats = _direction_stats(
                settled_hist,
                action="short",
                window=int(args.adaptive_window_trades),
            )
            long_stats = _direction_stats(
                settled_hist,
                action="long",
                window=int(args.adaptive_window_trades),
            )

            short_adjustment = "disabled"
            long_adjustment = "disabled"
            if args.adaptive_thresholds:
                new_short_shift, short_adjustment = _update_threshold_shift(
                    current_shift=short_shift_used,
                    stats=short_stats,
                    min_trades=int(args.adaptive_min_trades),
                    target_win_rate=float(args.adaptive_target_win_rate),
                    target_net_return=float(args.adaptive_target_net_return),
                    step=float(args.adaptive_step),
                    max_shift=float(args.adaptive_max_shift),
                )
                new_long_shift, long_adjustment = _update_threshold_shift(
                    current_shift=long_shift_used,
                    stats=long_stats,
                    min_trades=int(args.adaptive_min_trades),
                    target_win_rate=float(args.adaptive_target_win_rate),
                    target_net_return=float(args.adaptive_target_net_return),
                    step=float(args.adaptive_step),
                    max_shift=float(args.adaptive_max_shift),
                )
                state["short_threshold_shift"] = float(new_short_shift)
                state["long_threshold_shift"] = float(new_long_shift)

            if args.risk_governor:
                _apply_risk_governor(
                    state,
                    max_rolling_drawdown=float(args.max_rolling_drawdown),
                    max_consecutive_losses=int(args.max_consecutive_losses),
                    cooldown_runs=int(args.cooldown_runs),
                )

            equity = max(1e-9, _safe_float(state.get("equity", 1.0), 1.0))
            equity_peak = max(equity, _safe_float(state.get("equity_peak", equity), equity))
            paper_drawdown = 0.0 if equity_peak <= 0 else max(0.0, 1.0 - (equity / equity_peak))
            cooldown_remaining = int(_safe_float(state.get("cooldown_remaining", 0), 0))
            risk_lock_active = bool(args.risk_governor and cooldown_remaining > 0)
            risk_lock_reason = str(state.get("risk_lock_reason", "")) if risk_lock_active else ""

            if risk_lock_active and payload.get("action") in {"long", "short"}:
                payload["action"] = "hold"
                payload["order_action"] = "hold"
                payload["confidence"] = 0.0
                payload["expected_net_return_selected"] = 0.0
                payload["recommended_margin_eur"] = 0.0
                payload["recommended_notional_eur"] = 0.0
                payload["max_loss_if_stop_eur"] = 0.0
                payload["decision_reason"] = f"trade blocked by risk governor ({risk_lock_reason})"

            emitted = _should_emit(payload["action"], last_action, args.signal_mode)
            payload["signal_emitted"] = bool(emitted)

            if bool(payload.get("drift_flag", False)):
                drift_streak += 1
            else:
                drift_streak = 0
            payload["drift_streak"] = int(drift_streak)

            if emitted and payload["action"] in {"long", "short"}:
                signal_context = {
                    "run_time_utc": run_time_utc,
                    "action": str(payload.get("action", "")),
                    "order_action": str(payload.get("order_action", "")),
                    "short_probability": float(_safe_float(payload.get("short_probability"), 0.0)),
                    "long_probability": float(_safe_float(payload.get("long_probability"), 0.0)),
                    "short_threshold": float(_safe_float(payload.get("short_threshold"), 0.0)),
                    "long_threshold": float(_safe_float(payload.get("long_threshold"), 0.0)),
                    "short_model_disagreement": float(_safe_float(payload.get("short_model_disagreement"), 0.0)),
                    "long_model_disagreement": float(_safe_float(payload.get("long_model_disagreement"), 0.0)),
                    "confidence": float(_safe_float(payload.get("confidence"), 0.0)),
                    "expected_net_return_selected": float(_safe_float(payload.get("expected_net_return_selected"), 0.0)),
                    "decision_reason": str(payload.get("decision_reason", "")),
                }
                _record_signal_sample(
                    state,
                    action=str(payload["action"]),
                    price=current_price,
                    run_idx=runs,
                    max_pending=int(args.feedback_history_size),
                    context=signal_context,
                )

            payload["feedback_settled_now"] = int(len(settled_now))
            payload["feedback_total_settled"] = int(len(state.get("settled_signals", [])))
            payload["feedback_pending"] = int(len(state.get("pending_signals", [])))
            payload["adaptive_thresholds_enabled"] = bool(args.adaptive_thresholds)
            payload["adaptive_short_shift_next"] = float(_safe_float(state.get("short_threshold_shift", 0.0), 0.0))
            payload["adaptive_long_shift_next"] = float(_safe_float(state.get("long_threshold_shift", 0.0), 0.0))
            payload["adaptive_short_adjustment"] = short_adjustment
            payload["adaptive_long_adjustment"] = long_adjustment
            payload["adaptive_short_win_rate"] = float(short_stats.get("win_rate", 0.0))
            payload["adaptive_long_win_rate"] = float(long_stats.get("win_rate", 0.0))
            payload["adaptive_short_avg_net_return"] = float(short_stats.get("avg_net_return", 0.0))
            payload["adaptive_long_avg_net_return"] = float(long_stats.get("avg_net_return", 0.0))
            payload["adaptive_short_trade_count"] = int(short_stats.get("count", 0))
            payload["adaptive_long_trade_count"] = int(long_stats.get("count", 0))
            payload["risk_governor_enabled"] = bool(args.risk_governor)
            payload["risk_lock_active"] = bool(risk_lock_active)
            payload["risk_lock_reason"] = risk_lock_reason
            payload["risk_cooldown_remaining"] = int(cooldown_remaining)
            payload["paper_equity"] = float(equity)
            payload["paper_equity_peak"] = float(equity_peak)
            payload["paper_drawdown"] = float(paper_drawdown)
            payload["paper_max_drawdown"] = float(_safe_float(state.get("max_drawdown", paper_drawdown), paper_drawdown))
            payload["paper_loss_streak"] = int(_safe_float(state.get("loss_streak", 0), 0))

            _print_signal(payload, emitted)
            _append_jsonl(log_path, payload)
            if settled_now and getattr(args, "execution_ledger_file", None):
                append_execution_rows(Path(args.execution_ledger_file), settled_now)

            if emitted and args.webhook_url:
                _send_webhook(args.webhook_url, payload, args.webhook_timeout)

            last_action = payload["action"]

            if args.risk_governor and cooldown_remaining > 0:
                state["cooldown_remaining"] = max(0, cooldown_remaining - 1)
                if int(_safe_float(state.get("cooldown_remaining", 0), 0)) == 0:
                    state["risk_lock_reason"] = ""

            should_retrain = (
                args.auto_retrain
                and drift_streak >= args.drift_persist_runs
                and (runs - last_retrain_run) >= args.retrain_cooldown_runs
            )
            if should_retrain:
                event_payload = {
                    "run_time_utc": run_time_utc,
                    "signal_emitted": False,
                    "event": "auto_retrain",
                    "drift_streak": int(drift_streak),
                }
                try:
                    retrain_info = _trigger_retrain(args)
                    event_payload.update(retrain_info)
                    print(f"[RETRAIN] {run_time_utc} auto retrain completed")
                    last_retrain_run = runs
                    drift_streak = 0
                    base_short_threshold, base_long_threshold = _resolve_base_thresholds(args)
                except Exception as exc:
                    event_payload["status"] = "error"
                    event_payload["error"] = str(exc)
                    print(f"[RETRAIN-ERROR] {run_time_utc} {exc}")
                _append_jsonl(log_path, event_payload)

            _save_monitor_state(state_path, state)

        except Exception as exc:
            error_payload = {
                "run_time_utc": run_time_utc,
                "signal_emitted": False,
                "error": str(exc),
            }
            print(f"[ERROR] {run_time_utc} {exc}")
            _append_jsonl(log_path, error_payload)
            _save_monitor_state(state_path, state)

        if args.max_runs is not None and runs >= args.max_runs:
            break

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
