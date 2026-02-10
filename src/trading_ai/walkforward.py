from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score, roc_auc_score

from trading_ai.labels import (
    make_long_labels,
    make_long_labels_triple_barrier,
    make_short_labels,
    make_short_labels_triple_barrier,
)
from trading_ai.multi_timeframe import (
    build_multi_timeframe_features,
    load_candle_frames,
    parse_aux_intervals,
)
from trading_ai.models import DeepShortModel, DeepTemporalCNNModel, MLShortModel, TreeShortModel, build_sequences


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Optional[float]:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_prob))


def _safe_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    p = np.clip(y_prob.astype(float), 1e-6, 1 - 1e-6)
    if len(np.unique(y_true)) < 2:
        return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))
    return float(log_loss(y_true, p))


def _metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def _optimize_ensemble_weight(y_true: np.ndarray, p_ml: np.ndarray, p_dl: np.ndarray) -> Tuple[float, float]:
    best_w = 0.5
    best_loss = math.inf
    for w in np.linspace(0.0, 1.0, 41):
        p = w * p_dl + (1.0 - w) * p_ml
        loss = _safe_log_loss(y_true, p)
        if loss < best_loss:
            best_loss = loss
            best_w = float(w)
    return best_w, float(best_loss)


def _find_best_threshold_by_f1(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.30, 0.80, 51):
        pred = (y_prob >= t).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return best_t, best_f1


def _find_best_threshold_by_pnl(
    y_prob: np.ndarray,
    fwd_ret: np.ndarray,
    fee_rate: float,
    min_trades: int,
    direction: str,
) -> Tuple[float, Dict[str, float]]:
    best_t = 0.6
    best_score = -math.inf
    best_stats = {"trades": 0.0, "avg_return": 0.0, "total_return": 0.0}

    sign = -1.0 if direction == "short" else 1.0
    net_returns = np.clip(sign * fwd_ret.astype(float) - 2.0 * fee_rate, -0.95, None)

    for t in np.linspace(0.30, 0.90, 61):
        mask = y_prob >= t
        n = int(np.sum(mask))
        if n < max(1, min_trades):
            continue

        selected = net_returns[mask]
        total_return = float(np.prod(1.0 + selected) - 1.0)
        if total_return > best_score:
            best_score = total_return
            best_t = float(t)
            best_stats = {
                "trades": float(n),
                "avg_return": float(np.mean(selected)),
                "total_return": total_return,
            }

    return best_t, best_stats


def _fit_calibrator(y_true: np.ndarray, y_prob: np.ndarray, method: str):
    if method == "none":
        return None
    if len(np.unique(y_true)) < 2:
        return None
    if len(np.unique(np.round(y_prob, 6))) < 3:
        return None

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(y_prob.astype(float), y_true.astype(float))
    return calibrator


def _apply_calibrator(calibrator, probs: np.ndarray) -> np.ndarray:
    if calibrator is None:
        return probs.astype(float)
    return np.asarray(calibrator.transform(probs.astype(float)), dtype=float)


def _parse_horizon_multipliers(raw: str) -> List[int]:
    out = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        v = int(token)
        if v <= 0:
            raise ValueError("multi-horizon multipliers must be positive integers")
        out.append(v)
    if not out:
        out = [1]
    if 1 not in out:
        out.append(1)
    return sorted(set(out))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dual-direction walk-forward evaluation")

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=str, help="Path to local OHLCV CSV")
    src.add_argument("--market", type=str, help="Bitvavo market, e.g. BTC-EUR")

    parser.add_argument("--interval", type=str, default="5m")
    parser.add_argument("--limit", type=int, default=8000)
    parser.add_argument(
        "--aux-intervals",
        type=str,
        default="1m,1h",
        help="Comma-separated auxiliary intervals to merge",
    )

    parser.add_argument("--horizon-bars", type=int, default=12)
    parser.add_argument(
        "--label-method",
        choices=["fixed", "triple_barrier"],
        default="triple_barrier",
        help="Target generation method",
    )
    parser.add_argument("--drop-threshold", type=float, default=0.003)
    parser.add_argument("--rise-threshold", type=float, default=0.003)
    parser.add_argument("--tb-take-profit", type=float, default=0.01)
    parser.add_argument("--tb-stop-loss", type=float, default=0.01)
    parser.add_argument("--multi-horizon-multipliers", type=str, default="1,2,4")
    parser.add_argument(
        "--target-objective",
        choices=["direction", "pnl_utility"],
        default="pnl_utility",
        help="Direction labels or fee-aware utility labels",
    )
    parser.add_argument(
        "--utility-target-margin",
        type=float,
        default=0.0,
        help="Minimum net utility required for positive utility target",
    )
    parser.add_argument(
        "--utility-borrow-rate-per-bar",
        type=float,
        default=0.0,
        help="Short borrow/funding cost fraction charged per bar in utility target",
    )
    parser.add_argument("--seq-len", type=int, default=48)

    parser.add_argument("--train-size", type=int, default=3000)
    parser.add_argument("--val-size", type=int, default=700)
    parser.add_argument("--test-size", type=int, default=700)
    parser.add_argument("--step-size", type=int, default=700)
    parser.add_argument("--max-folds", type=int, default=10)
    parser.add_argument("--expanding-train", action="store_true")
    parser.add_argument(
        "--purge-bars",
        type=int,
        default=0,
        help="Rows removed before each validation/test boundary to reduce leakage",
    )
    parser.add_argument(
        "--embargo-bars",
        type=int,
        default=0,
        help="Rows skipped after each boundary before using data for next window",
    )

    parser.add_argument("--dl-epochs", type=int, default=10)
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

    parser.add_argument("--min-direction-separation", type=float, default=0.05)
    parser.add_argument("--min-horizon-consensus", type=float, default=0.67)

    parser.add_argument("--output-dir", type=str, default="models/walkforward")

    return parser.parse_args()


def _window_bounds(
    n_rows: int,
    train_size: int,
    val_size: int,
    test_size: int,
    step_size: int,
    max_folds: int,
    expanding_train: bool,
) -> List[Tuple[int, int, int, int, int]]:
    bounds = []

    if expanding_train:
        fold = 0
        while fold < max_folds:
            train_start = 0
            train_end = train_size + fold * step_size
            val_start = train_end
            val_end = val_start + val_size
            test_start = val_end
            test_end = test_start + test_size
            if test_end > n_rows:
                break
            bounds.append((train_start, train_end, val_start, val_end, test_end))
            fold += 1
        return bounds

    train_start = 0
    fold = 0
    while fold < max_folds:
        train_end = train_start + train_size
        val_start = train_end
        val_end = val_start + val_size
        test_start = val_end
        test_end = test_start + test_size
        if test_end > n_rows:
            break
        bounds.append((train_start, train_end, val_start, val_end, test_end))
        train_start += step_size
        fold += 1

    return bounds


def _purged_indices_for_fold(
    *,
    train_start: int,
    train_end: int,
    val_start: int,
    val_end: int,
    test_end: int,
    purge_bars: int,
    embargo_bars: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    purge = max(0, int(purge_bars))
    embargo = max(0, int(embargo_bars))
    test_start = val_end

    train_end_eff = max(train_start, train_end - purge)
    val_start_eff = min(val_end, val_start + embargo)
    val_end_eff = max(val_start_eff, val_end - purge)
    test_start_eff = min(test_end, test_start + embargo)

    train_idx = np.arange(train_start, train_end_eff)
    val_idx = np.arange(val_start_eff, val_end_eff)
    test_idx = np.arange(test_start_eff, test_end)

    info = {
        "train_start": int(train_start),
        "train_end": int(train_end_eff),
        "val_start": int(val_start_eff),
        "val_end": int(val_end_eff),
        "test_start": int(test_start_eff),
        "test_end": int(test_end),
        "purge_bars": int(purge),
        "embargo_bars": int(embargo),
    }
    return train_idx, val_idx, test_idx, info


def _train_direction_fold(
    *,
    direction: str,
    x: np.ndarray,
    y: np.ndarray,
    work: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    feature_count: int,
    args: argparse.Namespace,
) -> Tuple[Dict, pd.DataFrame]:
    y_train = y[train_idx]
    if len(np.unique(y_train.astype(int))) < 2:
        raise ValueError(f"{direction}: train split has one class")

    ml_model = MLShortModel()
    ml_model.fit(x[train_idx], y_train)
    tree_model: Optional[TreeShortModel] = None
    if not bool(getattr(args, "disable_model_diversity", False)):
        try:
            tree_model = TreeShortModel()
            tree_model.fit(x[train_idx], y_train)
        except Exception:
            tree_model = None

    seq_x, seq_y, seq_rows = build_sequences(x, y, seq_len=args.seq_len)
    if len(seq_rows) == 0:
        raise ValueError(f"{direction}: no sequences")

    seq_train_mask = np.isin(seq_rows, train_idx)
    seq_val_mask = np.isin(seq_rows, val_idx)
    if seq_train_mask.sum() == 0 or seq_val_mask.sum() == 0:
        raise ValueError(f"{direction}: empty sequence train/val")

    deep_model = DeepShortModel(
        input_size=feature_count,
        hidden_size=args.dl_hidden,
        epochs=args.dl_epochs,
        batch_size=args.dl_batch_size,
        lr=args.dl_lr,
        patience=args.dl_patience,
    )
    tcn_model: Optional[DeepTemporalCNNModel] = None

    history = list(
        deep_model.fit(
            seq_x[seq_train_mask],
            seq_y[seq_train_mask],
            seq_x[seq_val_mask],
            seq_y[seq_val_mask],
        )
    )
    history_tcn = []
    if not bool(getattr(args, "disable_model_diversity", False)):
        try:
            tcn_model = DeepTemporalCNNModel(
                input_size=feature_count,
                channels=int(getattr(args, "tcn_channels", args.dl_hidden)),
                dropout=float(getattr(args, "tcn_dropout", 0.2)),
                epochs=args.dl_epochs,
                batch_size=args.dl_batch_size,
                lr=args.dl_lr,
                patience=args.dl_patience,
            )
            history_tcn = list(
                tcn_model.fit(
                    seq_x[seq_train_mask],
                    seq_y[seq_train_mask],
                    seq_x[seq_val_mask],
                    seq_y[seq_val_mask],
                )
            )
        except Exception:
            tcn_model = None
            history_tcn = []

    p_ml_all = ml_model.predict_proba(x)
    if tree_model is not None:
        p_tree_all = tree_model.predict_proba(x)
    else:
        p_tree_all = p_ml_all

    p_dl_seq = deep_model.predict_proba(seq_x)
    dl_by_row = {int(r): float(p) for r, p in zip(seq_rows, p_dl_seq)}
    if tcn_model is not None:
        p_tcn_seq = tcn_model.predict_proba(seq_x)
        tcn_by_row = {int(r): float(p) for r, p in zip(seq_rows, p_tcn_seq)}
    else:
        tcn_by_row = {}

    val_rows = np.asarray([r for r in val_idx if int(r) in dl_by_row], dtype=int)
    test_rows = np.asarray([r for r in test_idx if int(r) in dl_by_row], dtype=int)
    if len(val_rows) == 0 or len(test_rows) == 0:
        raise ValueError(f"{direction}: no overlap rows for dl")

    p_ml_val = p_ml_all[val_rows]
    p_tree_val = p_tree_all[val_rows]
    p_classical_val = 0.5 * (p_ml_val + p_tree_val) if tree_model is not None else p_ml_val
    p_dl_val_lstm = np.asarray([dl_by_row[int(r)] for r in val_rows], dtype=np.float32)
    if tcn_model is not None:
        p_dl_val_tcn = np.asarray([tcn_by_row.get(int(r), dl_by_row[int(r)]) for r in val_rows], dtype=np.float32)
        p_dl_val = 0.5 * (p_dl_val_lstm + p_dl_val_tcn)
    else:
        p_dl_val_tcn = p_dl_val_lstm
        p_dl_val = p_dl_val_lstm
    y_val = y[val_rows]
    fwd_ret_val = work.loc[val_rows, "fwd_ret"].to_numpy(dtype=float)

    w_dl, val_logloss_raw = _optimize_ensemble_weight(y_val, p_classical_val, p_dl_val)
    p_val_raw = w_dl * p_dl_val + (1.0 - w_dl) * p_classical_val

    calibrator = _fit_calibrator(y_val, p_val_raw, method=args.calibration_method)
    p_val = _apply_calibrator(calibrator, p_val_raw)

    th_f1, best_f1 = _find_best_threshold_by_f1(y_val, p_val)
    th_pnl, pnl_stats = _find_best_threshold_by_pnl(
        p_val,
        fwd_ret_val,
        fee_rate=args.threshold_fee_rate,
        min_trades=args.threshold_min_trades,
        direction=direction,
    )
    threshold = th_pnl if args.threshold_objective == "pnl" else th_f1

    p_ml_test = p_ml_all[test_rows]
    p_tree_test = p_tree_all[test_rows]
    p_classical_test = 0.5 * (p_ml_test + p_tree_test) if tree_model is not None else p_ml_test
    p_dl_test_lstm = np.asarray([dl_by_row[int(r)] for r in test_rows], dtype=np.float32)
    if tcn_model is not None:
        p_dl_test_tcn = np.asarray([tcn_by_row.get(int(r), dl_by_row[int(r)]) for r in test_rows], dtype=np.float32)
        p_dl_test = 0.5 * (p_dl_test_lstm + p_dl_test_tcn)
    else:
        p_dl_test_tcn = p_dl_test_lstm
        p_dl_test = p_dl_test_lstm
    p_test_raw = w_dl * p_dl_test + (1.0 - w_dl) * p_classical_test
    p_test = _apply_calibrator(calibrator, p_test_raw)
    y_test = y[test_rows]

    metrics = {
        "validation": {
            "logloss_raw": float(val_logloss_raw),
            "logloss": _safe_log_loss(y_val, p_val),
            "auc": _safe_auc(y_val, p_val),
            "best_f1": float(best_f1),
            **_metrics_at_threshold(y_val, p_val, threshold),
        },
        "test": {
            "logloss": _safe_log_loss(y_test, p_test),
            "auc": _safe_auc(y_test, p_test),
            **_metrics_at_threshold(y_test, p_test, threshold),
        },
        "model": {
            "ensemble_dl_weight": float(w_dl),
            "ensemble_ml_weight": float(1.0 - w_dl),
            "threshold": float(threshold),
            "tree_enabled": bool(tree_model is not None),
            "tcn_enabled": bool(tcn_model is not None),
        },
        "threshold_tuning": {
            "f1_threshold": float(th_f1),
            "pnl_threshold": float(th_pnl),
            "pnl_threshold_trades": int(pnl_stats["trades"]),
            "pnl_threshold_total_return": float(pnl_stats["total_return"]),
        },
        "calibration": {
            "method": args.calibration_method,
            "enabled": bool(calibrator is not None),
        },
        "deep_epochs_ran": int(len(history)),
        "deep_epochs_ran_tcn": int(len(history_tcn)),
    }

    fwd_cols = [c for c in work.columns if c.startswith("fwd_ret_h")]
    pred = {
        "row_index": test_rows.astype(int),
        "timestamp": work.loc[test_rows, "timestamp"].astype(str).to_numpy(),
        "close": work.loc[test_rows, "close"].to_numpy(dtype=float),
        "target": y_test.astype(int),
        "fwd_ret": work.loc[test_rows, "fwd_ret"].to_numpy(dtype=float),
        "p_ml": p_classical_test.astype(float),
        "p_dl": p_dl_test.astype(float),
        "p_raw": p_test_raw.astype(float),
        "p": p_test.astype(float),
        "threshold": float(threshold),
    }
    tb_col = f"tb_ret_{direction}"
    if tb_col in work.columns:
        pred["tb_ret"] = work.loc[test_rows, tb_col].to_numpy(dtype=float)
    for c in fwd_cols:
        pred[c] = work.loc[test_rows, c].to_numpy(dtype=float)

    return metrics, pd.DataFrame(pred)


def _combine_fold_predictions(
    short_df: pd.DataFrame,
    long_df: pd.DataFrame,
    fee_rate: float,
    borrow_rate_per_bar: float,
    horizon_bars: int,
    min_direction_separation: float,
    min_horizon_consensus: float,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    short_renamed = short_df.rename(
        columns={
            "target": "target_short",
            "p_ml": "p_ml_short",
            "p_dl": "p_dl_short",
            "p_raw": "p_raw_short",
            "p": "p_short",
            "threshold": "threshold_short",
            "tb_ret": "tb_ret_short",
        }
    )
    long_renamed = long_df.rename(
        columns={
            "target": "target_long",
            "p_ml": "p_ml_long",
            "p_dl": "p_dl_long",
            "p_raw": "p_raw_long",
            "p": "p_long",
            "threshold": "threshold_long",
            "tb_ret": "tb_ret_long",
        }
    )
    long_keep = [
        "row_index",
        "target_long",
        "p_ml_long",
        "p_dl_long",
        "p_raw_long",
        "p_long",
        "threshold_long",
    ]
    if "tb_ret_long" in long_renamed.columns:
        long_keep.append("tb_ret_long")

    merged = short_renamed.merge(
        long_renamed[long_keep],
        on="row_index",
        how="left",
    )

    merged["p_long"] = merged["p_long"].fillna(1.0 - merged["p_short"])
    merged["threshold_long"] = merged["threshold_long"].fillna(merged["threshold_short"])
    if "tb_ret_short" not in merged.columns:
        merged["tb_ret_short"] = -pd.to_numeric(merged["fwd_ret"], errors="coerce")
    if "tb_ret_long" not in merged.columns:
        merged["tb_ret_long"] = pd.to_numeric(merged["fwd_ret"], errors="coerce")

    fwd_cols = [c for c in merged.columns if c.startswith("fwd_ret_h")]

    actions = []
    signal = []
    signal_ret = []

    for _, row in merged.iterrows():
        p_short = float(row["p_short"])
        p_long = float(row["p_long"])
        th_short = float(row["threshold_short"])
        th_long = float(row["threshold_long"])

        short_edge = p_short - th_short
        long_edge = p_long - th_long

        action = "hold"
        if short_edge >= 0 or long_edge >= 0:
            if short_edge >= long_edge:
                action = "short"
            else:
                action = "long"

        if action != "hold" and abs(p_long - p_short) < min_direction_separation:
            action = "hold"

        if action == "short":
            realized_dir = float(row["tb_ret_short"]) if np.isfinite(row["tb_ret_short"]) else -float(row["fwd_ret"])
            base_ret = realized_dir - 2.0 * fee_rate - (borrow_rate_per_bar * horizon_bars)
            horizon_rets = [
                (
                    -float(row[c])
                    - 2.0 * fee_rate
                    - (
                        borrow_rate_per_bar
                        * horizon_bars
                        * (
                            float(c.replace("fwd_ret_h", ""))
                            if c.startswith("fwd_ret_h") and c.replace("fwd_ret_h", "").isdigit()
                            else 1.0
                        )
                    )
                )
                for c in fwd_cols
                if np.isfinite(row[c])
            ]
        elif action == "long":
            realized_dir = float(row["tb_ret_long"]) if np.isfinite(row["tb_ret_long"]) else float(row["fwd_ret"])
            base_ret = realized_dir - 2.0 * fee_rate
            horizon_rets = [
                float(row[c]) - 2.0 * fee_rate
                for c in fwd_cols
                if np.isfinite(row[c])
            ]
        else:
            base_ret = 0.0
            horizon_rets = []

        if action != "hold" and horizon_rets:
            consensus = sum(1 for r in horizon_rets if r > 0) / len(horizon_rets)
            if consensus < min_horizon_consensus:
                action = "hold"
                base_ret = 0.0

        actions.append(action)
        is_signal = int(action in {"short", "long"})
        signal.append(is_signal)
        signal_ret.append(float(base_ret if is_signal else 0.0))

    merged["action"] = actions
    merged["signal"] = signal
    merged["signal_net_return"] = signal_ret

    signal_mask = merged["signal"] == 1
    if signal_mask.any():
        signal_returns = np.clip(merged.loc[signal_mask, "signal_net_return"].to_numpy(dtype=float), -0.95, None)
        total_return = float(np.prod(1.0 + signal_returns) - 1.0)
        avg_return = float(np.mean(signal_returns))
        n_signals = int(signal_mask.sum())
        n_long = int((merged.loc[signal_mask, "action"] == "long").sum())
        n_short = int((merged.loc[signal_mask, "action"] == "short").sum())
    else:
        total_return = 0.0
        avg_return = 0.0
        n_signals = 0
        n_long = 0
        n_short = 0

    stats = {
        "signal_count": n_signals,
        "signal_long_count": n_long,
        "signal_short_count": n_short,
        "avg_signal_net_return": avg_return,
        "total_signal_net_return": total_return,
    }

    return merged, stats


def _summarize_all_folds(fold_metrics: List[Dict], oos_predictions: pd.DataFrame) -> Dict:
    short_auc_values = [m["short"]["test"]["auc"] for m in fold_metrics if m["short"]["test"]["auc"] is not None]
    long_auc_values = [m["long"]["test"]["auc"] for m in fold_metrics if m["long"]["test"]["auc"] is not None]

    unique_oos = (
        oos_predictions.sort_values(["row_index", "fold_id"]).drop_duplicates(subset=["row_index"], keep="first")
        if len(oos_predictions)
        else oos_predictions
    )

    signal_mask = unique_oos.get("signal", pd.Series([], dtype=int)) == 1 if len(unique_oos) else np.array([], dtype=bool)

    if len(unique_oos) and signal_mask.any():
        net_rets = np.clip(unique_oos.loc[signal_mask, "signal_net_return"].to_numpy(dtype=float), -0.95, None)
        total_return = float(np.prod(1.0 + net_rets) - 1.0)
        avg_return = float(np.mean(net_rets))
        signal_count = int(np.sum(signal_mask))
        signal_long = int((unique_oos.loc[signal_mask, "action"] == "long").sum())
        signal_short = int((unique_oos.loc[signal_mask, "action"] == "short").sum())
        wins = int(np.sum(net_rets > 0))
        losses = int(np.sum(net_rets < 0))
        win_rate = float(wins / signal_count) if signal_count > 0 else 0.0
        gross_profit = float(np.sum(net_rets[net_rets > 0])) if wins > 0 else 0.0
        gross_loss = float(np.abs(np.sum(net_rets[net_rets < 0]))) if losses > 0 else 0.0
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 1e-12 else float("inf")
        eq_curve = np.cumprod(1.0 + net_rets)
        peaks = np.maximum.accumulate(eq_curve)
        drawdowns = 1.0 - (eq_curve / peaks)
        max_drawdown = float(np.max(drawdowns)) if len(drawdowns) else 0.0
        volatility = float(np.std(net_rets))
        sharpe_proxy = float((np.mean(net_rets) / (np.std(net_rets) + 1e-12)) * np.sqrt(len(net_rets)))
    else:
        total_return = 0.0
        avg_return = 0.0
        signal_count = 0
        signal_long = 0
        signal_short = 0
        win_rate = 0.0
        profit_factor = 0.0
        max_drawdown = 0.0
        volatility = 0.0
        sharpe_proxy = 0.0

    turnover_ratio = float(signal_count / max(1, len(unique_oos))) if len(unique_oos) else 0.0

    summary = {
        "folds": int(len(fold_metrics)),
        "mean_test_auc_short": float(np.mean(short_auc_values)) if short_auc_values else None,
        "mean_test_auc_long": float(np.mean(long_auc_values)) if long_auc_values else None,
        # Backward-compatible key used by agent gate.
        "oos_total_signal_net_return": total_return,
        "oos_avg_signal_net_return": avg_return,
        "oos_signal_count": signal_count,
        "oos_signal_long_count": signal_long,
        "oos_signal_short_count": signal_short,
        "oos_win_rate": win_rate,
        "oos_profit_factor": profit_factor,
        "oos_max_drawdown": max_drawdown,
        "oos_return_volatility": volatility,
        "oos_sharpe_proxy": sharpe_proxy,
        "oos_turnover_ratio": turnover_ratio,
        "oos_unique_rows": int(len(unique_oos)),
    }
    return summary


def main() -> None:
    args = _parse_args()

    if args.train_size <= 0 or args.val_size <= 0 or args.test_size <= 0:
        raise ValueError("train/val/test sizes must be > 0")
    if args.step_size <= 0:
        raise ValueError("step-size must be > 0")
    if args.max_folds <= 0:
        raise ValueError("max-folds must be > 0")
    if args.tb_take_profit <= 0 or args.tb_stop_loss <= 0:
        raise ValueError("--tb-take-profit and --tb-stop-loss must be > 0")
    if args.purge_bars < 0:
        raise ValueError("--purge-bars must be >= 0")
    if args.embargo_bars < 0:
        raise ValueError("--embargo-bars must be >= 0")
    if args.tcn_channels <= 0:
        raise ValueError("--tcn-channels must be > 0")
    if not (0.0 <= args.tcn_dropout < 1.0):
        raise ValueError("--tcn-dropout must be in [0,1)")

    multipliers = _parse_horizon_multipliers(args.multi_horizon_multipliers)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    aux_intervals_requested = parse_aux_intervals(args.aux_intervals, args.interval)
    candle_frames = load_candle_frames(
        csv_path=args.csv,
        market=args.market,
        base_interval=args.interval,
        aux_intervals=aux_intervals_requested,
        base_limit=args.limit,
    )
    feat_df, feature_cols, aux_intervals_used = build_multi_timeframe_features(
        candle_frames,
        base_interval=args.interval,
    )

    if args.label_method == "triple_barrier":
        short_target, fwd_ret, tb_ret_short = make_short_labels_triple_barrier(
            feat_df,
            horizon_bars=args.horizon_bars,
            take_profit=args.tb_take_profit,
            stop_loss=args.tb_stop_loss,
        )
        long_target, _, tb_ret_long = make_long_labels_triple_barrier(
            feat_df,
            horizon_bars=args.horizon_bars,
            take_profit=args.tb_take_profit,
            stop_loss=args.tb_stop_loss,
        )
    else:
        short_target, fwd_ret = make_short_labels(
            feat_df,
            horizon_bars=args.horizon_bars,
            drop_threshold=args.drop_threshold,
        )
        long_target, _ = make_long_labels(
            feat_df,
            horizon_bars=args.horizon_bars,
            rise_threshold=args.rise_threshold,
        )
        tb_ret_short = -fwd_ret
        tb_ret_long = fwd_ret

    work = feat_df[["timestamp", "close", "volume", *feature_cols]].copy()
    work["target_short_direction"] = short_target
    work["target_long_direction"] = long_target
    work["fwd_ret"] = fwd_ret
    work["tb_ret_short"] = tb_ret_short
    work["tb_ret_long"] = tb_ret_long
    if args.target_objective == "pnl_utility":
        short_net = (
            pd.to_numeric(work["tb_ret_short"], errors="coerce")
            - 2.0 * float(args.threshold_fee_rate)
            - float(args.utility_borrow_rate_per_bar) * float(args.horizon_bars)
        )
        long_net = pd.to_numeric(work["tb_ret_long"], errors="coerce") - 2.0 * float(args.threshold_fee_rate)
        work["target_short_utility"] = short_net
        work["target_long_utility"] = long_net
        work["target_short"] = (short_net >= float(args.utility_target_margin)).astype(float)
        work["target_long"] = (long_net >= float(args.utility_target_margin)).astype(float)
    else:
        work["target_short"] = work["target_short_direction"]
        work["target_long"] = work["target_long_direction"]
    work = work.dropna().reset_index(drop=True)

    for m in multipliers:
        col = f"fwd_ret_h{m}"
        if m == 1:
            work[col] = work["fwd_ret"]
        else:
            work[col] = work["close"].shift(-args.horizon_bars * m) / work["close"] - 1.0

    if len(work) < (args.train_size + args.val_size + args.test_size):
        raise ValueError(
            f"Not enough rows ({len(work)}) for one fold with train+val+test="
            f"{args.train_size + args.val_size + args.test_size}"
        )

    x = work[feature_cols].to_numpy(dtype=np.float32)
    y_short = work["target_short"].to_numpy(dtype=np.float32)
    y_long = work["target_long"].to_numpy(dtype=np.float32)

    bounds = _window_bounds(
        n_rows=len(work),
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        step_size=args.step_size,
        max_folds=args.max_folds,
        expanding_train=args.expanding_train,
    )
    if not bounds:
        raise ValueError("No valid folds created. Adjust sizes/step/max-folds")

    fold_metrics: List[Dict] = []
    fold_preds_parts: List[pd.DataFrame] = []
    fold_errors: List[Dict] = []

    for fold_id, (train_start, train_end, val_start, val_end, test_end) in enumerate(bounds, start=1):
        test_start = val_end
        print(
            f"Fold {fold_id}: train[{train_start}:{train_end}) "
            f"val[{val_start}:{val_end}) test[{test_start}:{test_end})"
        )

        train_idx, val_idx, test_idx, purged_info = _purged_indices_for_fold(
            train_start=train_start,
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            test_end=test_end,
            purge_bars=args.purge_bars,
            embargo_bars=args.embargo_bars,
        )
        if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
            fold_errors.append(
                {
                    "fold_id": fold_id,
                    "error": "empty train/val/test after purge/embargo",
                    "rows": purged_info,
                }
            )
            print("  skipped: empty train/val/test after purge/embargo")
            continue

        try:
            short_metrics, short_preds = _train_direction_fold(
                direction="short",
                x=x,
                y=y_short,
                work=work,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                feature_count=len(feature_cols),
                args=args,
            )
            long_metrics, long_preds = _train_direction_fold(
                direction="long",
                x=x,
                y=y_long,
                work=work,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                feature_count=len(feature_cols),
                args=args,
            )

            combined_preds, combined_stats = _combine_fold_predictions(
                short_preds,
                long_preds,
                fee_rate=args.threshold_fee_rate,
                borrow_rate_per_bar=args.utility_borrow_rate_per_bar,
                horizon_bars=args.horizon_bars,
                min_direction_separation=args.min_direction_separation,
                min_horizon_consensus=args.min_horizon_consensus,
            )
            combined_preds["fold_id"] = int(fold_id)

            metrics = {
                "fold_id": int(fold_id),
                "rows": {
                    **purged_info,
                },
                "samples": {
                    "train": int(len(train_idx)),
                    "val": int(len(val_idx)),
                    "test": int(len(test_idx)),
                },
                "short": short_metrics,
                "long": long_metrics,
                "combined": combined_stats,
            }

            fold_metrics.append(metrics)
            fold_preds_parts.append(combined_preds)
            print(
                f"  done: short_auc={short_metrics['test']['auc']} long_auc={long_metrics['test']['auc']} "
                f"signals={combined_stats['signal_count']} oos_ret={combined_stats['total_signal_net_return']:.4f}"
            )

        except Exception as exc:
            fold_errors.append(
                {
                    "fold_id": fold_id,
                    "error": str(exc),
                    "rows": purged_info,
                }
            )
            print(f"  skipped: {exc}")

    if not fold_metrics:
        raise RuntimeError(f"All folds failed. Errors: {fold_errors}")

    oos_predictions = pd.concat(fold_preds_parts, ignore_index=True) if fold_preds_parts else pd.DataFrame()

    summary = _summarize_all_folds(fold_metrics, oos_predictions)
    summary["failed_folds"] = len(fold_errors)
    summary["fold_errors"] = fold_errors

    config = {
        "source": {
            "csv": args.csv,
            "market": args.market,
            "interval": args.interval,
            "limit": args.limit,
        },
        "features": {
            "count": len(feature_cols),
            "seq_len": args.seq_len,
            "horizon_bars": args.horizon_bars,
            "label_method": args.label_method,
            "target_objective": args.target_objective,
            "utility_target_margin": args.utility_target_margin,
            "utility_borrow_rate_per_bar": args.utility_borrow_rate_per_bar,
            "drop_threshold": args.drop_threshold,
            "rise_threshold": args.rise_threshold,
            "tb_take_profit": args.tb_take_profit,
            "tb_stop_loss": args.tb_stop_loss,
            "multi_horizon_multipliers": multipliers,
            "multi_timeframes": {
                "base_interval": args.interval,
                "aux_intervals_requested": aux_intervals_requested,
                "aux_intervals_used": aux_intervals_used,
            },
        },
        "windows": {
            "train_size": args.train_size,
            "val_size": args.val_size,
            "test_size": args.test_size,
            "step_size": args.step_size,
            "max_folds": args.max_folds,
            "expanding_train": bool(args.expanding_train),
            "purge_bars": int(args.purge_bars),
            "embargo_bars": int(args.embargo_bars),
        },
        "training": {
            "dl_epochs": args.dl_epochs,
            "dl_hidden": args.dl_hidden,
            "dl_batch_size": args.dl_batch_size,
            "dl_lr": args.dl_lr,
            "dl_patience": args.dl_patience,
            "tcn_channels": args.tcn_channels,
            "tcn_dropout": args.tcn_dropout,
            "model_diversity_enabled": bool(not args.disable_model_diversity),
            "calibration_method": args.calibration_method,
        },
        "threshold": {
            "objective": args.threshold_objective,
            "fee_rate": args.threshold_fee_rate,
            "min_trades": args.threshold_min_trades,
        },
        "selection": {
            "min_direction_separation": args.min_direction_separation,
            "min_horizon_consensus": args.min_horizon_consensus,
        },
    }

    cfg_path = output_dir / "walkforward_config.json"
    folds_path = output_dir / "walkforward_folds.json"
    summary_path = output_dir / "walkforward_summary.json"
    preds_path = output_dir / "walkforward_oos_predictions.csv"

    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    folds_path.write_text(json.dumps(fold_metrics, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if len(oos_predictions):
        oos_predictions.to_csv(preds_path, index=False)

    print("Walk-forward complete")
    print(f"Successful folds: {len(fold_metrics)} / {len(bounds)}")
    print(f"Label method: {args.label_method}")
    print(f"Target objective: {args.target_objective}")
    print(f"Aux intervals used: {aux_intervals_used if aux_intervals_used else 'none'}")
    print(f"Mean test AUC short: {summary['mean_test_auc_short']}")
    print(f"Mean test AUC long: {summary['mean_test_auc_long']}")
    print(f"OOS total net return (combined signals): {summary['oos_total_signal_net_return']:.4f}")
    print(f"Saved: {cfg_path}, {folds_path}, {summary_path}, {preds_path}")


if __name__ == "__main__":
    main()
