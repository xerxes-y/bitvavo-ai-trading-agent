from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from trading_ai.labels import (
    make_long_labels,
    make_long_labels_triple_barrier,
    make_short_labels,
    make_short_labels_triple_barrier,
)
from trading_ai.execution_ledger import ledger_to_meta_dataset, read_execution_rows
from trading_ai.multi_timeframe import (
    build_multi_timeframe_features,
    load_candle_frames,
    parse_aux_intervals,
)
from trading_ai.models import (
    DeepShortModel,
    DeepTemporalCNNModel,
    MLShortModel,
    TreeShortModel,
    build_sequences,
)
from trading_ai.regime import REGIME_NAMES, compute_regime_labels, fit_regime_classifier
from trading_ai.returns import fit_return_model_bundle


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Optional[float]:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_prob))


def _safe_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    p = np.clip(y_prob.astype(float), 1e-6, 1 - 1e-6)
    if len(np.unique(y_true)) < 2:
        return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))
    return float(log_loss(y_true, p))


def _split_bounds(n_rows: int, train_frac: float, val_frac: float) -> Tuple[int, int]:
    train_end = int(n_rows * train_frac)
    val_end = int(n_rows * (train_frac + val_frac))
    train_end = max(1, min(train_end, n_rows - 2))
    val_end = max(train_end + 1, min(val_end, n_rows - 1))
    return train_end, val_end


def _purged_split_indices(
    *,
    n_rows: int,
    train_end: int,
    val_end: int,
    purge_bars: int,
    embargo_bars: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    purge = max(0, int(purge_bars))
    embargo = max(0, int(embargo_bars))

    train_end_eff = max(1, train_end - purge)
    val_start_eff = min(val_end, train_end + embargo)
    val_end_eff = max(val_start_eff, val_end - purge)
    test_start_eff = min(n_rows, val_end + embargo)

    train_idx = np.arange(0, train_end_eff)
    val_idx = np.arange(val_start_eff, val_end_eff)
    test_idx = np.arange(test_start_eff, n_rows)

    split_info = {
        "train_start": 0,
        "train_end": int(train_end_eff),
        "val_start": int(val_start_eff),
        "val_end": int(val_end_eff),
        "test_start": int(test_start_eff),
        "test_end": int(n_rows),
        "purge_bars": int(purge),
        "embargo_bars": int(embargo),
    }
    return train_idx, val_idx, test_idx, split_info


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

    direction_sign = -1.0 if direction == "short" else 1.0
    net_returns = direction_sign * fwd_ret.astype(float) - 2.0 * fee_rate
    net_returns = np.clip(net_returns, -0.95, None)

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


def _metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def _parse_horizon_multipliers(raw: str) -> List[int]:
    out = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value <= 0:
            raise ValueError("multi-horizon multipliers must be positive integers")
        out.append(value)

    if not out:
        out = [1]

    if 1 not in out:
        out.append(1)

    return sorted(set(out))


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


META_FEATURE_COLS = [
    "p_short",
    "p_long",
    "short_edge",
    "long_edge",
    "edge_selected",
    "prob_gap",
    "short_disagreement",
    "long_disagreement",
    "directional_conflict",
    "action_is_short",
]

STACKER_FEATURE_COLS = [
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


def _build_stacker_features(
    *,
    p_ml: np.ndarray,
    p_dl: np.ndarray,
    p_base: np.ndarray,
    p_ml_lr: np.ndarray,
    p_ml_tree: np.ndarray,
    p_dl_lstm: np.ndarray,
    p_dl_tcn: np.ndarray,
) -> np.ndarray:
    gap_ml_tree = np.abs(p_ml_lr - p_ml_tree)
    gap_dl_tcn = np.abs(p_dl_lstm - p_dl_tcn)
    gap_base_ml = np.abs(p_base - p_ml)
    gap_base_dl = np.abs(p_base - p_dl)
    return np.column_stack(
        [
            p_ml,
            p_dl,
            p_base,
            p_ml_lr,
            p_ml_tree,
            p_dl_lstm,
            p_dl_tcn,
            gap_ml_tree,
            gap_dl_tcn,
            gap_base_ml,
            gap_base_dl,
        ]
    )


def _fit_direction_stacker(
    *,
    y_val: np.ndarray,
    y_test: np.ndarray,
    p_ml_val: np.ndarray,
    p_dl_val: np.ndarray,
    p_base_val: np.ndarray,
    p_ml_lr_val: np.ndarray,
    p_ml_tree_val: np.ndarray,
    p_dl_lstm_val: np.ndarray,
    p_dl_tcn_val: np.ndarray,
    p_ml_test: np.ndarray,
    p_dl_test: np.ndarray,
    p_base_test: np.ndarray,
    p_ml_lr_test: np.ndarray,
    p_ml_tree_test: np.ndarray,
    p_dl_lstm_test: np.ndarray,
    p_dl_tcn_test: np.ndarray,
) -> Dict[str, object]:
    out: Dict[str, object] = {
        "enabled": False,
        "reason": "disabled",
        "model": None,
        "feature_cols": list(STACKER_FEATURE_COLS),
        "val_prob": p_base_val.astype(float),
        "test_prob": p_base_test.astype(float),
        "metrics": {},
    }

    if len(y_val) < 120:
        out["reason"] = "insufficient_validation_samples"
        return out
    if len(np.unique(y_val.astype(int))) < 2:
        out["reason"] = "validation_one_class"
        return out

    x_val = _build_stacker_features(
        p_ml=p_ml_val,
        p_dl=p_dl_val,
        p_base=p_base_val,
        p_ml_lr=p_ml_lr_val,
        p_ml_tree=p_ml_tree_val,
        p_dl_lstm=p_dl_lstm_val,
        p_dl_tcn=p_dl_tcn_val,
    )
    x_test = _build_stacker_features(
        p_ml=p_ml_test,
        p_dl=p_dl_test,
        p_base=p_base_test,
        p_ml_lr=p_ml_lr_test,
        p_ml_tree=p_ml_tree_test,
        p_dl_lstm=p_dl_lstm_test,
        p_dl_tcn=p_dl_tcn_test,
    )
    if not np.isfinite(x_val).all() or not np.isfinite(x_test).all():
        out["reason"] = "non_finite_features"
        return out

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1200,
                    class_weight="balanced",
                    C=1.0,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    model.fit(x_val, y_val.astype(int))
    val_prob = model.predict_proba(x_val)[:, 1].astype(float)
    test_prob = model.predict_proba(x_test)[:, 1].astype(float)

    out["enabled"] = True
    out["reason"] = "ok"
    out["model"] = model
    out["val_prob"] = val_prob
    out["test_prob"] = test_prob
    out["metrics"] = {
        "val_auc": _safe_auc(y_val.astype(int), val_prob),
        "test_auc": _safe_auc(y_test.astype(int), test_prob),
        "val_logloss": _safe_log_loss(y_val.astype(int), val_prob),
        "test_logloss": _safe_log_loss(y_test.astype(int), test_prob),
    }
    return out


def _fit_conformal_quantile(y_true: np.ndarray, y_prob: np.ndarray, alpha: float) -> Optional[float]:
    if len(y_true) < 40:
        return None
    if not (0.0 < float(alpha) < 1.0):
        return None
    scores = np.abs(y_true.astype(float) - y_prob.astype(float))
    if not np.isfinite(scores).all():
        return None
    q = float(np.quantile(scores, 1.0 - float(alpha)))
    return float(np.clip(q, 0.0, 1.0))


def _pick_candidate_action(
    p_short: float,
    p_long: float,
    short_threshold: float,
    long_threshold: float,
) -> Tuple[str, float, float]:
    short_edge = float(p_short - short_threshold)
    long_edge = float(p_long - long_threshold)

    short_ok = short_edge >= 0.0
    long_ok = long_edge >= 0.0
    if short_ok and long_ok:
        return ("short", short_edge, long_edge) if short_edge >= long_edge else ("long", short_edge, long_edge)
    if short_ok:
        return "short", short_edge, long_edge
    if long_ok:
        return "long", short_edge, long_edge
    return "hold", short_edge, long_edge


def _build_meta_dataset(
    pred_df: pd.DataFrame,
    *,
    fee_rate: float,
    min_target_return: float,
) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []

    for row in pred_df.itertuples(index=False):
        p_short = float(getattr(row, "p_short"))
        p_long = float(getattr(row, "p_long"))
        short_threshold = float(getattr(row, "enter_threshold_short"))
        long_threshold = float(getattr(row, "enter_threshold_long"))
        fwd_ret = float(getattr(row, "fwd_ret"))
        tb_ret_short = float(getattr(row, "tb_ret_short", np.nan))
        tb_ret_long = float(getattr(row, "tb_ret_long", np.nan))
        p_ml_short = float(getattr(row, "p_ml_short"))
        p_dl_short = float(getattr(row, "p_dl_short"))
        p_ml_long = float(getattr(row, "p_ml_long"))
        p_dl_long = float(getattr(row, "p_dl_long"))
        if not np.all(
            np.isfinite(
                [
                    p_short,
                    p_long,
                    short_threshold,
                    long_threshold,
                    fwd_ret,
                    p_ml_short,
                    p_dl_short,
                    p_ml_long,
                    p_dl_long,
                ]
            )
        ):
            continue

        action, short_edge, long_edge = _pick_candidate_action(
            p_short,
            p_long,
            short_threshold,
            long_threshold,
        )
        if action == "hold":
            continue

        if action == "short":
            realized_dir = tb_ret_short if np.isfinite(tb_ret_short) else -fwd_ret
            realized_net = realized_dir - 2.0 * fee_rate
        else:
            realized_dir = tb_ret_long if np.isfinite(tb_ret_long) else fwd_ret
            realized_net = realized_dir - 2.0 * fee_rate

        rows.append(
            {
                "row_index": int(getattr(row, "row_index")),
                "candidate_action": action,
                "realized_net_return": float(realized_net),
                "meta_target": int(realized_net >= min_target_return),
                "p_short": p_short,
                "p_long": p_long,
                "short_edge": short_edge,
                "long_edge": long_edge,
                "edge_selected": float(short_edge if action == "short" else long_edge),
                "prob_gap": float(abs(p_long - p_short)),
                "short_disagreement": float(abs(p_ml_short - p_dl_short)),
                "long_disagreement": float(abs(p_ml_long - p_dl_long)),
                "directional_conflict": float(max(0.0, p_short + p_long - 1.0)),
                "action_is_short": 1.0 if action == "short" else 0.0,
            }
        )

    return pd.DataFrame(rows)


def _safe_precision_recall(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    return (
        float(precision_score(y_true, y_pred, zero_division=0)),
        float(recall_score(y_true, y_pred, zero_division=0)),
    )


def _fit_meta_filter(
    *,
    val_pred_df: pd.DataFrame,
    test_pred_df: pd.DataFrame,
    fee_rate: float,
    min_target_return: float,
    min_confidence: float,
    execution_meta_df: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    result: Dict[str, object] = {
        "enabled": False,
        "reason": "disabled",
        "model": None,
        "val_samples": 0,
        "test_samples": 0,
        "feature_cols": list(META_FEATURE_COLS),
        "metrics": {},
        "test_scored": pd.DataFrame(),
    }

    val_meta = _build_meta_dataset(
        val_pred_df,
        fee_rate=fee_rate,
        min_target_return=min_target_return,
    )
    test_meta = _build_meta_dataset(
        test_pred_df,
        fee_rate=fee_rate,
        min_target_return=min_target_return,
    )

    result["val_samples"] = int(len(val_meta))
    result["test_samples"] = int(len(test_meta))

    ledger_samples_used = 0
    if isinstance(execution_meta_df, pd.DataFrame) and len(execution_meta_df):
        cols = [*META_FEATURE_COLS, "meta_target"]
        available_cols = [c for c in cols if c in execution_meta_df.columns]
        if len(available_cols) == len(cols):
            ledger_meta = execution_meta_df[cols].copy()
            ledger_meta = ledger_meta.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
            if len(ledger_meta):
                val_meta = pd.concat([val_meta, ledger_meta], ignore_index=True)
                ledger_samples_used = int(len(ledger_meta))

    if len(val_meta) < 80:
        result["reason"] = "insufficient_validation_samples"
        result["metrics"] = {"ledger_samples_used": int(ledger_samples_used)}
        return result

    y_val = val_meta["meta_target"].to_numpy(dtype=int)
    if len(np.unique(y_val)) < 2:
        result["reason"] = "validation_has_one_class"
        return result

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1200,
                    class_weight="balanced",
                    C=1.0,
                    solver="lbfgs",
                ),
            ),
        ]
    )

    x_val = val_meta[META_FEATURE_COLS].to_numpy(dtype=float)
    model.fit(x_val, y_val)

    val_prob = model.predict_proba(x_val)[:, 1]
    val_pred = (val_prob >= min_confidence).astype(int)
    val_precision, val_recall = _safe_precision_recall(y_val, val_pred)

    metrics: Dict[str, object] = {
        "ledger_samples_used": int(ledger_samples_used),
        "validation": {
            "samples": int(len(y_val)),
            "positive_rate": float(np.mean(y_val)),
            "auc": _safe_auc(y_val, val_prob),
            "precision_at_threshold": val_precision,
            "recall_at_threshold": val_recall,
        }
    }

    scored_test = test_meta.copy()
    if len(test_meta):
        x_test = test_meta[META_FEATURE_COLS].to_numpy(dtype=float)
        y_test = test_meta["meta_target"].to_numpy(dtype=int)
        test_prob = model.predict_proba(x_test)[:, 1]
        test_pred = (test_prob >= min_confidence).astype(int)
        test_precision, test_recall = _safe_precision_recall(y_test, test_pred)

        scored_test["meta_trade_probability"] = test_prob.astype(float)
        scored_test["meta_trade_allowed"] = (scored_test["meta_trade_probability"] >= min_confidence).astype(int)

        metrics["test"] = {
            "samples": int(len(y_test)),
            "positive_rate": float(np.mean(y_test)) if len(y_test) else 0.0,
            "auc": _safe_auc(y_test, test_prob) if len(np.unique(y_test)) >= 2 else None,
            "precision_at_threshold": test_precision,
            "recall_at_threshold": test_recall,
        }
    else:
        metrics["test"] = {
            "samples": 0,
            "positive_rate": 0.0,
            "auc": None,
            "precision_at_threshold": 0.0,
            "recall_at_threshold": 0.0,
        }

    result["enabled"] = True
    result["reason"] = "ok"
    result["model"] = model
    result["metrics"] = metrics
    result["test_scored"] = scored_test
    return result


def _feature_reference_stats(df: pd.DataFrame, feature_cols: List[str], train_idx: np.ndarray) -> Dict[str, Dict[str, float]]:
    if len(train_idx) == 0:
        return {}

    train_view = df.iloc[train_idx]
    ref: Dict[str, Dict[str, float]] = {}
    for col in feature_cols:
        values = pd.to_numeric(train_view[col], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 20:
            continue
        mean = float(np.mean(values))
        std = float(np.std(values))
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 1e-12:
            continue
        ref[col] = {"mean": mean, "std": std}
    return ref


def _train_regime_specialists(
    *,
    work: pd.DataFrame,
    x: np.ndarray,
    y_short: np.ndarray,
    y_long: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    feature_count: int,
    args: argparse.Namespace,
    output_dir: Path,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    router_cfg: Dict[str, object] = {
        "enabled": False,
        "regime_vol_window": int(args.regime_vol_window),
        "regime_trend_window": int(args.regime_trend_window),
        "regimes": {},
    }
    router_metrics: Dict[str, object] = {
        "enabled": False,
        "trained_regimes": [],
        "skipped_regimes": {},
    }

    regime_labels = compute_regime_labels(
        work,
        vol_window=int(args.regime_vol_window),
        trend_window=int(args.regime_trend_window),
    )
    work["regime_label"] = regime_labels

    for regime_name in REGIME_NAMES:
        train_reg = train_idx[regime_labels.iloc[train_idx].to_numpy() == regime_name]
        val_reg = val_idx[regime_labels.iloc[val_idx].to_numpy() == regime_name]
        test_reg = test_idx[regime_labels.iloc[test_idx].to_numpy() == regime_name]

        counts = {
            "train": int(len(train_reg)),
            "val": int(len(val_reg)),
            "test": int(len(test_reg)),
        }
        if (
            len(train_reg) < int(args.regime_min_train_samples)
            or len(val_reg) < int(args.regime_min_val_samples)
            or len(test_reg) < int(args.regime_min_test_samples)
        ):
            router_metrics["skipped_regimes"][regime_name] = {
                "reason": "insufficient_samples",
                "counts": counts,
            }
            continue

        try:
            short_res = _train_directional_model(
                direction="short",
                x=x,
                y=y_short,
                work=work,
                train_idx=train_reg,
                val_idx=val_reg,
                test_idx=test_reg,
                seq_len=args.seq_len,
                feature_count=feature_count,
                args=args,
            )
            long_res = _train_directional_model(
                direction="long",
                x=x,
                y=y_long,
                work=work,
                train_idx=train_reg,
                val_idx=val_reg,
                test_idx=test_reg,
                seq_len=args.seq_len,
                feature_count=feature_count,
                args=args,
            )
        except Exception as exc:
            router_metrics["skipped_regimes"][regime_name] = {
                "reason": str(exc),
                "counts": counts,
            }
            continue

        short_ml_path = output_dir / f"short_ml_model_regime_{regime_name}.joblib"
        short_tree_path = output_dir / f"short_tree_model_regime_{regime_name}.joblib"
        short_dl_path = output_dir / f"short_deep_model_regime_{regime_name}.pt"
        short_tcn_path = output_dir / f"short_tcn_model_regime_{regime_name}.pt"
        short_stacker_path = output_dir / f"short_stacker_model_regime_{regime_name}.joblib"
        long_ml_path = output_dir / f"long_ml_model_regime_{regime_name}.joblib"
        long_tree_path = output_dir / f"long_tree_model_regime_{regime_name}.joblib"
        long_dl_path = output_dir / f"long_deep_model_regime_{regime_name}.pt"
        long_tcn_path = output_dir / f"long_tcn_model_regime_{regime_name}.pt"
        long_stacker_path = output_dir / f"long_stacker_model_regime_{regime_name}.joblib"
        short_cal_path = output_dir / f"short_calibrator_regime_{regime_name}.joblib"
        long_cal_path = output_dir / f"long_calibrator_regime_{regime_name}.joblib"

        short_res["ml_model"].save(str(short_ml_path))
        short_res["deep_model"].save(str(short_dl_path))
        long_res["ml_model"].save(str(long_ml_path))
        long_res["deep_model"].save(str(long_dl_path))
        if short_res.get("tree_model") is not None:
            short_res["tree_model"].save(str(short_tree_path))
        if short_res.get("tcn_model") is not None:
            short_res["tcn_model"].save(str(short_tcn_path))
        if long_res.get("tree_model") is not None:
            long_res["tree_model"].save(str(long_tree_path))
        if long_res.get("tcn_model") is not None:
            long_res["tcn_model"].save(str(long_tcn_path))
        if short_res.get("stacker_model") is not None:
            joblib.dump(short_res["stacker_model"], short_stacker_path)
        if long_res.get("stacker_model") is not None:
            joblib.dump(long_res["stacker_model"], long_stacker_path)

        if short_res["calibrator"] is not None:
            joblib.dump(short_res["calibrator"], short_cal_path)
        if long_res["calibrator"] is not None:
            joblib.dump(long_res["calibrator"], long_cal_path)

        router_cfg["regimes"][regime_name] = {
            "sample_counts": counts,
            "short": short_res["metrics"]["model"],
            "long": long_res["metrics"]["model"],
            "model_files": {
                "short_ml": short_ml_path.name,
                "short_tree": short_tree_path.name if short_res.get("tree_model") is not None else None,
                "short_deep": short_dl_path.name,
                "short_tcn": short_tcn_path.name if short_res.get("tcn_model") is not None else None,
                "short_stacker": short_stacker_path.name if short_res.get("stacker_model") is not None else None,
                "short_calibrator": short_cal_path.name if short_res["calibrator"] is not None else None,
                "long_ml": long_ml_path.name,
                "long_tree": long_tree_path.name if long_res.get("tree_model") is not None else None,
                "long_deep": long_dl_path.name,
                "long_tcn": long_tcn_path.name if long_res.get("tcn_model") is not None else None,
                "long_stacker": long_stacker_path.name if long_res.get("stacker_model") is not None else None,
                "long_calibrator": long_cal_path.name if long_res["calibrator"] is not None else None,
            },
            "conformal": {
                "short_quantile": (
                    float(short_res.get("conformal_quantile"))
                    if short_res.get("conformal_quantile") is not None
                    else None
                ),
                "long_quantile": (
                    float(long_res.get("conformal_quantile"))
                    if long_res.get("conformal_quantile") is not None
                    else None
                ),
            },
        }
        router_metrics["trained_regimes"].append(regime_name)

    router_enabled = len(router_cfg["regimes"]) > 0
    router_cfg["enabled"] = bool(router_enabled)
    router_metrics["enabled"] = bool(router_enabled)
    return router_cfg, router_metrics


def _merge_directional_predictions(short_df: pd.DataFrame, long_df: pd.DataFrame) -> pd.DataFrame:
    long_keep_cols = [
        "row_index",
        "target_long",
        "p_ml_long",
        "p_dl_long",
        "p_ensemble_raw_long",
        "p_ensemble_base_long",
        "p_stacker_long",
        "p_ensemble_long",
        "enter_threshold_long",
    ]
    optional_cols = ["p_ensemble_base_long", "p_stacker_long"]
    long_keep_cols = [c for c in long_keep_cols if c in long_df.columns or c not in optional_cols]
    if "tb_ret_long" in long_df.columns:
        long_keep_cols.append("tb_ret_long")

    merged = short_df.merge(
        long_df[long_keep_cols],
        on="row_index",
        how="left",
    )
    merged["p_ml_long"] = merged["p_ml_long"].fillna(1.0 - merged["p_ml_short"])
    merged["p_dl_long"] = merged["p_dl_long"].fillna(1.0 - merged["p_dl_short"])
    merged["p_ensemble_raw_long"] = merged["p_ensemble_raw_long"].fillna(1.0 - merged["p_ensemble_raw_short"])
    if "p_ensemble_base_long" in merged.columns:
        merged["p_ensemble_base_long"] = merged["p_ensemble_base_long"].fillna(1.0 - merged.get("p_ensemble_base_short", merged["p_ensemble_short"]))
    if "p_stacker_long" in merged.columns:
        merged["p_stacker_long"] = merged["p_stacker_long"].fillna(1.0 - merged.get("p_stacker_short", merged["p_ensemble_short"]))
    merged["p_ensemble_long"] = merged["p_ensemble_long"].fillna(1.0 - merged["p_ensemble_short"])
    merged["enter_threshold_long"] = merged["enter_threshold_long"].fillna(merged["enter_threshold_short"])
    merged["target_long"] = merged["target_long"].fillna(0).astype(int)
    if "tb_ret_short" not in merged.columns:
        merged["tb_ret_short"] = -pd.to_numeric(merged["fwd_ret"], errors="coerce")
    if "tb_ret_long" not in merged.columns:
        merged["tb_ret_long"] = pd.to_numeric(merged["fwd_ret"], errors="coerce")
    merged["tb_ret_short"] = pd.to_numeric(merged["tb_ret_short"], errors="coerce")
    merged["tb_ret_long"] = pd.to_numeric(merged["tb_ret_long"], errors="coerce")
    merged["p_short"] = merged["p_ensemble_short"]
    merged["p_long"] = merged["p_ensemble_long"].fillna(1.0 - merged["p_ensemble_short"])
    return merged


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train hybrid ML+DL dual-direction predictor")

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=str, help="Path to local OHLCV CSV")
    src.add_argument("--market", type=str, help="Bitvavo market, e.g. BTC-EUR")

    parser.add_argument("--interval", type=str, default="5m", help="Candle interval for Bitvavo")
    parser.add_argument("--limit", type=int, default=4000, help="Number of candles to fetch")
    parser.add_argument(
        "--aux-intervals",
        type=str,
        default="1m,1h",
        help="Comma-separated auxiliary intervals to merge (multi-timeframe brain)",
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
    parser.add_argument(
        "--multi-horizon-multipliers",
        type=str,
        default="1,2,4",
        help="Comma-separated horizon multipliers (relative to --horizon-bars)",
    )

    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument(
        "--purge-bars",
        type=int,
        default=0,
        help="Rows removed before split boundaries to reduce leakage",
    )
    parser.add_argument(
        "--embargo-bars",
        type=int,
        default=0,
        help="Rows skipped after split boundaries before next segment",
    )

    parser.add_argument("--dl-epochs", type=int, default=25)
    parser.add_argument("--dl-hidden", type=int, default=64)
    parser.add_argument("--dl-batch-size", type=int, default=128)
    parser.add_argument("--dl-lr", type=float, default=1e-3)
    parser.add_argument("--dl-patience", type=int, default=5)
    parser.add_argument("--tcn-channels", type=int, default=64)
    parser.add_argument("--tcn-dropout", type=float, default=0.2)
    parser.add_argument("--disable-model-diversity", action="store_true")

    parser.add_argument("--threshold-objective", choices=["f1", "pnl"], default="pnl")
    parser.add_argument("--threshold-fee-rate", type=float, default=0.001)
    parser.add_argument("--threshold-min-trades", type=int, default=20)
    parser.add_argument(
        "--target-objective",
        choices=["direction", "pnl_utility"],
        default="pnl_utility",
        help="Training target objective: direction labels or fee-aware utility labels",
    )
    parser.add_argument(
        "--utility-target-margin",
        type=float,
        default=0.0,
        help="Minimum net utility required for positive class when --target-objective=pnl_utility",
    )
    parser.add_argument(
        "--utility-borrow-rate-per-bar",
        type=float,
        default=0.0,
        help="Borrow/funding cost per bar used in utility target for short labels",
    )
    parser.add_argument(
        "--conformal-alpha",
        type=float,
        default=0.10,
        help="Miscoverage rate for conformal uncertainty interval (smaller => wider interval)",
    )
    parser.add_argument("--disable-conformal-gate", action="store_true")

    parser.add_argument("--calibration-method", choices=["none", "isotonic"], default="isotonic")
    parser.add_argument("--disable-meta-filter", action="store_true")
    parser.add_argument("--disable-meta-stacker", action="store_true")
    parser.add_argument("--meta-min-confidence", type=float, default=0.55)
    parser.add_argument("--meta-target-min-return", type=float, default=0.0)
    parser.add_argument("--execution-ledger", type=str, default=None)
    parser.add_argument("--execution-ledger-max-rows", type=int, default=5000)
    parser.add_argument("--disable-return-models", action="store_true")
    parser.add_argument("--enable-regime-models", action="store_true")
    parser.add_argument("--regime-vol-window", type=int, default=48)
    parser.add_argument("--regime-trend-window", type=int, default=96)
    parser.add_argument("--regime-min-train-samples", type=int, default=250)
    parser.add_argument("--regime-min-val-samples", type=int, default=80)
    parser.add_argument("--regime-min-test-samples", type=int, default=80)
    parser.add_argument(
        "--drift-threshold",
        type=float,
        default=0.55,
        help="Default normalized drift score threshold stored in config",
    )

    parser.add_argument("--output-dir", type=str, default="models")

    return parser.parse_args()


def _train_directional_model(
    *,
    direction: str,
    x: np.ndarray,
    y: np.ndarray,
    work: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seq_len: int,
    feature_count: int,
    args: argparse.Namespace,
) -> Dict:
    if direction not in {"short", "long"}:
        raise ValueError("direction must be short or long")

    y_train = y[train_idx]
    if len(np.unique(y_train.astype(int))) < 2:
        raise ValueError(f"{direction} train split has only one class")

    ml_model = MLShortModel()
    ml_model.fit(x[train_idx], y_train)

    tree_model: Optional[TreeShortModel] = None
    tree_enabled = not bool(getattr(args, "disable_model_diversity", False))
    if tree_enabled:
        try:
            tree_model = TreeShortModel()
            tree_model.fit(x[train_idx], y_train)
        except Exception:
            tree_model = None

    seq_x, seq_y, seq_rows = build_sequences(x, y, seq_len=seq_len)
    if len(seq_rows) == 0:
        raise ValueError(f"{direction}: no sequences were built")

    seq_train_mask = np.isin(seq_rows, train_idx)
    seq_val_mask = np.isin(seq_rows, val_idx)
    if seq_train_mask.sum() == 0 or seq_val_mask.sum() == 0:
        raise ValueError(f"{direction}: sequence train/val split is empty")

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

    seq_probs_lstm = deep_model.predict_proba(seq_x)
    dl_by_row = {int(row): float(prob) for row, prob in zip(seq_rows, seq_probs_lstm)}
    if tcn_model is not None:
        seq_probs_tcn = tcn_model.predict_proba(seq_x)
        tcn_by_row = {int(row): float(prob) for row, prob in zip(seq_rows, seq_probs_tcn)}
    else:
        tcn_by_row = {}

    val_rows = np.asarray([r for r in val_idx if int(r) in dl_by_row], dtype=int)
    test_rows = np.asarray([r for r in test_idx if int(r) in dl_by_row], dtype=int)
    if len(val_rows) == 0 or len(test_rows) == 0:
        raise ValueError(f"{direction}: no overlapping val/test rows for DL")

    p_ml_val = p_ml_all[val_rows]
    p_tree_val = p_tree_all[val_rows]
    p_classical_val = 0.5 * (p_ml_val + p_tree_val) if tree_model is not None else p_ml_val

    p_dl_lstm_val = np.asarray([dl_by_row[int(r)] for r in val_rows], dtype=np.float32)
    if tcn_model is not None:
        p_dl_tcn_val = np.asarray([tcn_by_row.get(int(r), dl_by_row[int(r)]) for r in val_rows], dtype=np.float32)
        p_deep_val = 0.5 * (p_dl_lstm_val + p_dl_tcn_val)
    else:
        p_dl_tcn_val = p_dl_lstm_val
        p_deep_val = p_dl_lstm_val
    y_val = y[val_rows]
    fwd_ret_val = work.loc[val_rows, "fwd_ret"].to_numpy(dtype=float)

    ensemble_w, val_logloss_raw = _optimize_ensemble_weight(y_val, p_classical_val, p_deep_val)
    p_ens_val_raw = ensemble_w * p_deep_val + (1.0 - ensemble_w) * p_classical_val

    calibrator = _fit_calibrator(y_val, p_ens_val_raw, method=args.calibration_method)
    p_ens_val = _apply_calibrator(calibrator, p_ens_val_raw)

    p_ml_test = p_ml_all[test_rows]
    p_tree_test = p_tree_all[test_rows]
    p_classical_test = 0.5 * (p_ml_test + p_tree_test) if tree_model is not None else p_ml_test

    p_dl_lstm_test = np.asarray([dl_by_row[int(r)] for r in test_rows], dtype=np.float32)
    if tcn_model is not None:
        p_dl_tcn_test = np.asarray([tcn_by_row.get(int(r), dl_by_row[int(r)]) for r in test_rows], dtype=np.float32)
        p_deep_test = 0.5 * (p_dl_lstm_test + p_dl_tcn_test)
    else:
        p_dl_tcn_test = p_dl_lstm_test
        p_deep_test = p_dl_lstm_test

    p_ens_test_raw = ensemble_w * p_deep_test + (1.0 - ensemble_w) * p_classical_test
    p_ens_test = _apply_calibrator(calibrator, p_ens_test_raw)
    y_test = y[test_rows]

    stacker_result: Dict[str, object] = {
        "enabled": False,
        "reason": "disabled_by_flag",
        "model": None,
        "feature_cols": list(STACKER_FEATURE_COLS),
        "val_prob": p_ens_val.astype(float),
        "test_prob": p_ens_test.astype(float),
        "metrics": {},
    }
    if not bool(getattr(args, "disable_meta_stacker", False)):
        stacker_result = _fit_direction_stacker(
            y_val=y_val.astype(int),
            y_test=y_test.astype(int),
            p_ml_val=p_classical_val.astype(float),
            p_dl_val=p_deep_val.astype(float),
            p_base_val=p_ens_val.astype(float),
            p_ml_lr_val=p_ml_val.astype(float),
            p_ml_tree_val=p_tree_val.astype(float),
            p_dl_lstm_val=p_dl_lstm_val.astype(float),
            p_dl_tcn_val=p_dl_tcn_val.astype(float),
            p_ml_test=p_classical_test.astype(float),
            p_dl_test=p_deep_test.astype(float),
            p_base_test=p_ens_test.astype(float),
            p_ml_lr_test=p_ml_test.astype(float),
            p_ml_tree_test=p_tree_test.astype(float),
            p_dl_lstm_test=p_dl_lstm_test.astype(float),
            p_dl_tcn_test=p_dl_tcn_test.astype(float),
        )

    p_final_val = np.asarray(stacker_result.get("val_prob", p_ens_val), dtype=float)
    p_final_test = np.asarray(stacker_result.get("test_prob", p_ens_test), dtype=float)

    threshold_f1, best_f1 = _find_best_threshold_by_f1(y_val, p_final_val)
    threshold_pnl, pnl_stats = _find_best_threshold_by_pnl(
        p_final_val,
        fwd_ret_val,
        fee_rate=args.threshold_fee_rate,
        min_trades=args.threshold_min_trades,
        direction=direction,
    )
    enter_threshold = threshold_pnl if args.threshold_objective == "pnl" else threshold_f1

    conformal_quantile = None
    if not bool(getattr(args, "disable_conformal_gate", False)):
        conformal_quantile = _fit_conformal_quantile(
            y_true=y_val.astype(int),
            y_prob=p_final_val.astype(float),
            alpha=float(getattr(args, "conformal_alpha", 0.10)),
        )

    metrics = {
        "validation": {
            "logloss_raw": float(val_logloss_raw),
            "logloss": _safe_log_loss(y_val, p_final_val),
            "auc": _safe_auc(y_val, p_final_val),
            "best_f1": float(best_f1),
            **_metrics_at_threshold(y_val, p_final_val, enter_threshold),
        },
        "test": {
            "logloss": _safe_log_loss(y_test, p_final_test),
            "auc": _safe_auc(y_test, p_final_test),
            **_metrics_at_threshold(y_test, p_final_test, enter_threshold),
        },
        "model": {
            "ensemble_dl_weight": float(ensemble_w),
            "ensemble_ml_weight": float(1.0 - ensemble_w),
            "enter_threshold": float(enter_threshold),
            "model_diversity_enabled": bool(tree_model is not None or tcn_model is not None),
            "tree_enabled": bool(tree_model is not None),
            "tcn_enabled": bool(tcn_model is not None),
            "classical_ml_weight": 0.5 if tree_model is not None else 1.0,
            "classical_tree_weight": 0.5 if tree_model is not None else 0.0,
            "deep_lstm_weight": 0.5 if tcn_model is not None else 1.0,
            "deep_tcn_weight": 0.5 if tcn_model is not None else 0.0,
            "stacker_enabled": bool(stacker_result.get("enabled", False)),
            "stacker_reason": str(stacker_result.get("reason", "disabled")),
        },
        "calibration": {
            "method": args.calibration_method,
            "enabled": bool(calibrator is not None),
        },
        "stacker": dict(stacker_result.get("metrics", {})),
        "conformal": {
            "enabled": bool(conformal_quantile is not None),
            "alpha": float(getattr(args, "conformal_alpha", 0.10)),
            "quantile": float(conformal_quantile) if conformal_quantile is not None else None,
        },
        "threshold_tuning": {
            "f1_threshold": float(threshold_f1),
            "f1_at_f1_threshold": float(best_f1),
            "pnl_threshold": float(threshold_pnl),
            "pnl_threshold_trades": int(pnl_stats["trades"]),
            "pnl_threshold_avg_return": float(pnl_stats["avg_return"]),
            "pnl_threshold_total_return": float(pnl_stats["total_return"]),
        },
        "deep_training": [
            {"epoch": h.epoch, "train_loss": h.train_loss, "val_loss": h.val_loss} for h in history
        ],
        "deep_training_tcn": [
            {"epoch": h.epoch, "train_loss": h.train_loss, "val_loss": h.val_loss} for h in history_tcn
        ],
    }

    fwd_cols = [c for c in work.columns if c.startswith("fwd_ret_h")]

    pred_data = {
        "row_index": test_rows.astype(int),
        "timestamp": work.loc[test_rows, "timestamp"].astype(str).to_numpy(),
        "close": work.loc[test_rows, "close"].to_numpy(dtype=float),
        "volume": work.loc[test_rows, "volume"].to_numpy(dtype=float),
        "target": y_test.astype(int),
        "fwd_ret": work.loc[test_rows, "fwd_ret"].to_numpy(dtype=float),
        "p_ml": p_classical_test.astype(float),
        "p_dl": p_deep_test.astype(float),
        "p_ml_lr": p_ml_test.astype(float),
        "p_ml_tree": p_tree_test.astype(float),
        "p_dl_lstm": p_dl_lstm_test.astype(float),
        "p_dl_tcn": p_dl_tcn_test.astype(float),
        "p_ensemble_raw": p_ens_test_raw.astype(float),
        "p_ensemble_base": p_ens_test.astype(float),
        "p_stacker": p_final_test.astype(float),
        "p_ensemble": p_final_test.astype(float),
        "enter_threshold": float(enter_threshold),
    }
    tb_col = f"tb_ret_{direction}"
    if tb_col in work.columns:
        pred_data["tb_ret"] = work.loc[test_rows, tb_col].to_numpy(dtype=float)
    for c in fwd_cols:
        pred_data[c] = work.loc[test_rows, c].to_numpy(dtype=float)

    pred_test_df = pd.DataFrame(pred_data)

    pred_val_data = {
        "row_index": val_rows.astype(int),
        "timestamp": work.loc[val_rows, "timestamp"].astype(str).to_numpy(),
        "close": work.loc[val_rows, "close"].to_numpy(dtype=float),
        "volume": work.loc[val_rows, "volume"].to_numpy(dtype=float),
        "target": y_val.astype(int),
        "fwd_ret": work.loc[val_rows, "fwd_ret"].to_numpy(dtype=float),
        "p_ml": p_classical_val.astype(float),
        "p_dl": p_deep_val.astype(float),
        "p_ml_lr": p_ml_val.astype(float),
        "p_ml_tree": p_tree_val.astype(float),
        "p_dl_lstm": p_dl_lstm_val.astype(float),
        "p_dl_tcn": p_dl_tcn_val.astype(float),
        "p_ensemble_raw": p_ens_val_raw.astype(float),
        "p_ensemble_base": p_ens_val.astype(float),
        "p_stacker": p_final_val.astype(float),
        "p_ensemble": p_final_val.astype(float),
        "enter_threshold": float(enter_threshold),
    }
    if tb_col in work.columns:
        pred_val_data["tb_ret"] = work.loc[val_rows, tb_col].to_numpy(dtype=float)
    for c in fwd_cols:
        pred_val_data[c] = work.loc[val_rows, c].to_numpy(dtype=float)

    pred_val_df = pd.DataFrame(pred_val_data)

    return {
        "direction": direction,
        "ml_model": ml_model,
        "tree_model": tree_model,
        "deep_model": deep_model,
        "tcn_model": tcn_model,
        "calibrator": calibrator,
        "stacker_model": stacker_result.get("model"),
        "stacker_feature_cols": stacker_result.get("feature_cols", list(STACKER_FEATURE_COLS)),
        "conformal_quantile": conformal_quantile,
        "metrics": metrics,
        "pred_val_df": pred_val_df,
        "pred_test_df": pred_test_df,
    }


def main() -> None:
    args = _parse_args()

    if args.train_frac <= 0 or args.val_frac <= 0 or (args.train_frac + args.val_frac) >= 0.95:
        raise ValueError("Choose train/val fractions so train+val < 0.95 and each > 0")
    if args.tb_take_profit <= 0 or args.tb_stop_loss <= 0:
        raise ValueError("--tb-take-profit and --tb-stop-loss must be > 0")
    if args.purge_bars < 0:
        raise ValueError("--purge-bars must be >= 0")
    if args.embargo_bars < 0:
        raise ValueError("--embargo-bars must be >= 0")
    if args.tcn_channels <= 0:
        raise ValueError("--tcn-channels must be > 0")
    if not (0.0 <= args.tcn_dropout < 1.0):
        raise ValueError("--tcn-dropout must be in [0, 1)")
    if args.execution_ledger_max_rows <= 0:
        raise ValueError("--execution-ledger-max-rows must be > 0")
    if not (0.0 <= args.conformal_alpha < 0.5):
        raise ValueError("--conformal-alpha must be in [0, 0.5)")
    if args.regime_vol_window <= 0 or args.regime_trend_window <= 0:
        raise ValueError("--regime-vol-window and --regime-trend-window must be > 0")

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
    work["target_short"] = short_target
    work["target_long"] = long_target
    work["fwd_ret"] = fwd_ret
    work["tb_ret_short"] = tb_ret_short
    work["tb_ret_long"] = tb_ret_long
    work = work.dropna().reset_index(drop=True)

    if len(work) < 500:
        raise ValueError(
            f"Not enough rows after feature/label prep: {len(work)}. Try more candles (--limit) or smaller seq/horizon."
        )

    multipliers = _parse_horizon_multipliers(args.multi_horizon_multipliers)
    for m in multipliers:
        col = f"fwd_ret_h{m}"
        if m == 1:
            work[col] = work["fwd_ret"]
        else:
            work[col] = work["close"].shift(-args.horizon_bars * m) / work["close"] - 1.0

    x = work[feature_cols].to_numpy(dtype=np.float32)
    if args.target_objective == "pnl_utility":
        short_net = (
            pd.to_numeric(work["tb_ret_short"], errors="coerce")
            - 2.0 * float(args.threshold_fee_rate)
            - float(args.utility_borrow_rate_per_bar) * float(args.horizon_bars)
        )
        long_net = pd.to_numeric(work["tb_ret_long"], errors="coerce") - 2.0 * float(args.threshold_fee_rate)
        y_short = (short_net >= float(args.utility_target_margin)).to_numpy(dtype=np.float32)
        y_long = (long_net >= float(args.utility_target_margin)).to_numpy(dtype=np.float32)
        work["target_short_utility"] = short_net.to_numpy(dtype=float)
        work["target_long_utility"] = long_net.to_numpy(dtype=float)
    else:
        y_short = work["target_short"].to_numpy(dtype=np.float32)
        y_long = work["target_long"].to_numpy(dtype=np.float32)

    n_rows = len(work)
    train_end, val_end = _split_bounds(n_rows, args.train_frac, args.val_frac)

    train_idx, val_idx, test_idx, split_info = _purged_split_indices(
        n_rows=n_rows,
        train_end=train_end,
        val_end=val_end,
        purge_bars=args.purge_bars,
        embargo_bars=args.embargo_bars,
    )
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Empty split after applying purge/embargo. Reduce --purge-bars/--embargo-bars.")

    short_result = _train_directional_model(
        direction="short",
        x=x,
        y=y_short,
        work=work,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        seq_len=args.seq_len,
        feature_count=len(feature_cols),
        args=args,
    )

    long_result = _train_directional_model(
        direction="long",
        x=x,
        y=y_long,
        work=work,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        seq_len=args.seq_len,
        feature_count=len(feature_cols),
        args=args,
    )

    short_ml_path = output_dir / "short_ml_model.joblib"
    short_tree_path = output_dir / "short_tree_model.joblib"
    short_dl_path = output_dir / "short_deep_model.pt"
    short_tcn_path = output_dir / "short_tcn_model.pt"
    short_stacker_path = output_dir / "short_stacker_model.joblib"
    long_ml_path = output_dir / "long_ml_model.joblib"
    long_tree_path = output_dir / "long_tree_model.joblib"
    long_dl_path = output_dir / "long_deep_model.pt"
    long_tcn_path = output_dir / "long_tcn_model.pt"
    long_stacker_path = output_dir / "long_stacker_model.joblib"
    short_calib_path = output_dir / "short_calibrator.joblib"
    long_calib_path = output_dir / "long_calibrator.joblib"

    # Legacy short artifact names kept for backward compatibility.
    legacy_ml_path = output_dir / "ml_model.joblib"
    legacy_dl_path = output_dir / "deep_model.pt"

    short_result["ml_model"].save(str(short_ml_path))
    short_result["deep_model"].save(str(short_dl_path))
    long_result["ml_model"].save(str(long_ml_path))
    long_result["deep_model"].save(str(long_dl_path))
    if short_result.get("tree_model") is not None:
        short_result["tree_model"].save(str(short_tree_path))
    if short_result.get("tcn_model") is not None:
        short_result["tcn_model"].save(str(short_tcn_path))
    if long_result.get("tree_model") is not None:
        long_result["tree_model"].save(str(long_tree_path))
    if long_result.get("tcn_model") is not None:
        long_result["tcn_model"].save(str(long_tcn_path))
    if short_result.get("stacker_model") is not None:
        joblib.dump(short_result["stacker_model"], short_stacker_path)
    if long_result.get("stacker_model") is not None:
        joblib.dump(long_result["stacker_model"], long_stacker_path)

    short_result["ml_model"].save(str(legacy_ml_path))
    short_result["deep_model"].save(str(legacy_dl_path))

    if short_result["calibrator"] is not None:
        joblib.dump(short_result["calibrator"], short_calib_path)
    if long_result["calibrator"] is not None:
        joblib.dump(long_result["calibrator"], long_calib_path)

    short_test_preds = short_result["pred_test_df"].rename(
        columns={
            "target": "target_short",
            "p_ml": "p_ml_short",
            "p_dl": "p_dl_short",
            "p_ensemble_raw": "p_ensemble_raw_short",
            "p_ensemble_base": "p_ensemble_base_short",
            "p_stacker": "p_stacker_short",
            "p_ensemble": "p_ensemble_short",
            "enter_threshold": "enter_threshold_short",
            "tb_ret": "tb_ret_short",
        }
    )
    long_test_preds = long_result["pred_test_df"].rename(
        columns={
            "target": "target_long",
            "p_ml": "p_ml_long",
            "p_dl": "p_dl_long",
            "p_ensemble_raw": "p_ensemble_raw_long",
            "p_ensemble_base": "p_ensemble_base_long",
            "p_stacker": "p_stacker_long",
            "p_ensemble": "p_ensemble_long",
            "enter_threshold": "enter_threshold_long",
            "tb_ret": "tb_ret_long",
        }
    )

    short_val_preds = short_result["pred_val_df"].rename(
        columns={
            "target": "target_short",
            "p_ml": "p_ml_short",
            "p_dl": "p_dl_short",
            "p_ensemble_raw": "p_ensemble_raw_short",
            "p_ensemble_base": "p_ensemble_base_short",
            "p_stacker": "p_stacker_short",
            "p_ensemble": "p_ensemble_short",
            "enter_threshold": "enter_threshold_short",
            "tb_ret": "tb_ret_short",
        }
    )
    long_val_preds = long_result["pred_val_df"].rename(
        columns={
            "target": "target_long",
            "p_ml": "p_ml_long",
            "p_dl": "p_dl_long",
            "p_ensemble_raw": "p_ensemble_raw_long",
            "p_ensemble_base": "p_ensemble_base_long",
            "p_stacker": "p_stacker_long",
            "p_ensemble": "p_ensemble_long",
            "enter_threshold": "enter_threshold_long",
            "tb_ret": "tb_ret_long",
        }
    )

    merged = _merge_directional_predictions(short_test_preds, long_test_preds)
    merged_val = _merge_directional_predictions(short_val_preds, long_val_preds)

    test_pred_df = pd.DataFrame(
        {
            "row_index": merged["row_index"].astype(int),
            "timestamp": merged["timestamp"],
            "close": merged["close"],
            "volume": merged["volume"],
            "target": merged["target_short"].astype(int),
            "target_short": merged["target_short"].astype(int),
            "target_long": merged["target_long"].fillna(0).astype(int),
            "fwd_ret": merged["fwd_ret"],
            "tb_ret_short": merged["tb_ret_short"],
            "tb_ret_long": merged["tb_ret_long"],
            "p_ml": merged["p_ml_short"],
            "p_dl": merged["p_dl_short"],
            "p_ensemble": merged["p_ensemble_short"],
            "p_short": merged["p_short"],
            "p_long": merged["p_long"],
            "p_ml_short": merged["p_ml_short"],
            "p_dl_short": merged["p_dl_short"],
            "p_ensemble_raw_short": merged["p_ensemble_raw_short"],
            "p_ensemble_base_short": merged.get("p_ensemble_base_short", merged["p_ensemble_short"]),
            "p_stacker_short": merged.get("p_stacker_short", merged["p_ensemble_short"]),
            "p_ensemble_short": merged["p_ensemble_short"],
            "p_ml_long": merged["p_ml_long"],
            "p_dl_long": merged["p_dl_long"],
            "p_ensemble_raw_long": merged["p_ensemble_raw_long"],
            "p_ensemble_base_long": merged.get("p_ensemble_base_long", merged["p_ensemble_long"]),
            "p_stacker_long": merged.get("p_stacker_long", merged["p_ensemble_long"]),
            "p_ensemble_long": merged["p_ensemble_long"],
            "enter_threshold_short": merged["enter_threshold_short"],
            "enter_threshold_long": merged["enter_threshold_long"],
        }
    )
    for m in multipliers:
        c = f"fwd_ret_h{m}"
        if c in merged.columns:
            test_pred_df[c] = merged[c]

    meta_model_path = output_dir / "trade_filter_model.joblib"
    execution_meta_df = pd.DataFrame()
    if args.execution_ledger:
        ledger_df = read_execution_rows(
            Path(args.execution_ledger),
            max_rows=int(args.execution_ledger_max_rows),
        )
        execution_meta_df = ledger_to_meta_dataset(
            ledger_df=ledger_df,
            min_target_return=float(args.meta_target_min_return),
        )
    meta_result: Dict[str, object] = {
        "enabled": False,
        "reason": "disabled_by_flag",
        "metrics": {},
        "test_scored": pd.DataFrame(),
    }
    if not args.disable_meta_filter:
        meta_result = _fit_meta_filter(
            val_pred_df=merged_val,
            test_pred_df=merged,
            fee_rate=args.threshold_fee_rate,
            min_target_return=args.meta_target_min_return,
            min_confidence=args.meta_min_confidence,
            execution_meta_df=execution_meta_df,
        )

    if bool(meta_result.get("enabled")) and meta_result.get("model") is not None:
        joblib.dump(meta_result["model"], meta_model_path)
        scored = meta_result.get("test_scored", pd.DataFrame())
        if isinstance(scored, pd.DataFrame) and len(scored):
            scored_keep = scored[
                [
                    "row_index",
                    "candidate_action",
                    "realized_net_return",
                    "meta_target",
                    "meta_trade_probability",
                    "meta_trade_allowed",
                ]
            ].rename(
                columns={
                    "candidate_action": "meta_candidate_action",
                    "realized_net_return": "meta_realized_net_return",
                }
            )
            test_pred_df = test_pred_df.merge(scored_keep, on="row_index", how="left")
    else:
        test_pred_df["meta_candidate_action"] = "hold"
        test_pred_df["meta_realized_net_return"] = np.nan
        test_pred_df["meta_target"] = np.nan
        test_pred_df["meta_trade_probability"] = np.nan
        test_pred_df["meta_trade_allowed"] = 0

    feature_reference = _feature_reference_stats(work, feature_cols, train_idx=train_idx)
    meta_enabled = bool(meta_result.get("enabled")) and meta_model_path.exists()
    regime_router_cfg: Dict[str, object] = {"enabled": False, "regimes": {}}
    regime_router_metrics: Dict[str, object] = {
        "enabled": False,
        "trained_regimes": [],
        "skipped_regimes": {},
    }
    if bool(args.enable_regime_models):
        regime_router_cfg, regime_router_metrics = _train_regime_specialists(
            work=work,
            x=x,
            y_short=y_short,
            y_long=y_long,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            feature_count=len(feature_cols),
            args=args,
            output_dir=output_dir,
        )

    regime_labels = compute_regime_labels(
        work,
        vol_window=int(args.regime_vol_window),
        trend_window=int(args.regime_trend_window),
    )
    regime_classifier_path = output_dir / "regime_classifier.joblib"
    regime_classifier_result = fit_regime_classifier(
        work=work,
        feature_cols=feature_cols,
        regime_labels=regime_labels,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        min_train_samples=max(250, int(args.regime_min_train_samples)),
        min_eval_samples=max(80, int(min(args.regime_min_val_samples, args.regime_min_test_samples))),
    )
    regime_classifier_enabled = bool(regime_classifier_result.get("enabled")) and regime_classifier_result.get("model") is not None
    if regime_classifier_enabled:
        joblib.dump(regime_classifier_result["model"], regime_classifier_path)

    return_model_short_path = output_dir / "return_model_short.joblib"
    return_model_long_path = output_dir / "return_model_long.joblib"
    return_model_short_result: Dict[str, object] = {"enabled": False, "reason": "disabled_by_flag", "metrics": {}}
    return_model_long_result: Dict[str, object] = {"enabled": False, "reason": "disabled_by_flag", "metrics": {}}
    if not args.disable_return_models:
        return_model_short_result = fit_return_model_bundle(
            train_pred_df=merged_val,
            test_pred_df=merged,
            direction="short",
        )
        return_model_long_result = fit_return_model_bundle(
            train_pred_df=merged_val,
            test_pred_df=merged,
            direction="long",
        )
        if bool(return_model_short_result.get("enabled")) and return_model_short_result.get("model") is not None:
            joblib.dump(return_model_short_result["model"], return_model_short_path)
        if bool(return_model_long_result.get("enabled")) and return_model_long_result.get("model") is not None:
            joblib.dump(return_model_long_result["model"], return_model_long_path)

    if "meta_trade_probability" not in test_pred_df.columns:
        test_pred_df["meta_trade_probability"] = np.nan
    if "meta_trade_allowed" not in test_pred_df.columns:
        test_pred_df["meta_trade_allowed"] = 0
    if "meta_candidate_action" not in test_pred_df.columns:
        test_pred_df["meta_candidate_action"] = "hold"
    if "meta_realized_net_return" not in test_pred_df.columns:
        test_pred_df["meta_realized_net_return"] = np.nan
    if "meta_target" not in test_pred_df.columns:
        test_pred_df["meta_target"] = np.nan
    test_pred_df["meta_trade_allowed"] = pd.to_numeric(test_pred_df["meta_trade_allowed"], errors="coerce").fillna(0).astype(int)

    config = {
        "model_version": "dual_direction_v4",
        "feature_cols": feature_cols,
        "seq_len": args.seq_len,
        "horizon_bars": args.horizon_bars,
        "label_method": args.label_method,
        "drop_threshold": args.drop_threshold,
        "rise_threshold": args.rise_threshold,
        "tb_take_profit": args.tb_take_profit,
        "tb_stop_loss": args.tb_stop_loss,
        "multi_horizon_multipliers": multipliers,
        "target_objective": args.target_objective,
        "utility_target_margin": args.utility_target_margin,
        "utility_borrow_rate_per_bar": args.utility_borrow_rate_per_bar,
        "multi_timeframes": {
            "base_interval": args.interval,
            "aux_intervals_requested": aux_intervals_requested,
            "aux_intervals_used": aux_intervals_used,
        },
        "short": short_result["metrics"]["model"],
        "long": long_result["metrics"]["model"],
        "meta_filter": {
            "enabled": meta_enabled,
            "min_confidence": args.meta_min_confidence,
            "target_min_return": args.meta_target_min_return,
            "feature_cols": META_FEATURE_COLS,
            "reason": meta_result.get("reason", "disabled"),
        },
        "stacker": {
            "enabled": bool(short_result.get("stacker_model") is not None and long_result.get("stacker_model") is not None),
            "feature_cols": list(STACKER_FEATURE_COLS),
            "short_enabled": bool(short_result.get("stacker_model") is not None),
            "long_enabled": bool(long_result.get("stacker_model") is not None),
        },
        "conformal": {
            "enabled": bool(not args.disable_conformal_gate),
            "alpha": float(args.conformal_alpha),
            "short_quantile": (
                float(short_result.get("conformal_quantile"))
                if short_result.get("conformal_quantile") is not None
                else None
            ),
            "long_quantile": (
                float(long_result.get("conformal_quantile"))
                if long_result.get("conformal_quantile") is not None
                else None
            ),
        },
        "model_diversity": {
            "enabled": bool(not args.disable_model_diversity),
            "tcn_channels": int(args.tcn_channels),
            "tcn_dropout": float(args.tcn_dropout),
        },
        "drift": {
            "threshold_default": args.drift_threshold,
            "feature_reference": feature_reference,
        },
        "split": split_info,
        "regime_router": regime_router_cfg,
        "regime_classifier": {
            "enabled": bool(regime_classifier_enabled),
            "model_file": regime_classifier_path.name if regime_classifier_enabled else None,
            "reason": regime_classifier_result.get("reason", "disabled"),
        },
        "return_models": {
            "enabled": bool(
                (return_model_short_result.get("enabled") is True)
                and (return_model_long_result.get("enabled") is True)
            ),
            "short_enabled": bool(return_model_short_result.get("enabled")),
            "long_enabled": bool(return_model_long_result.get("enabled")),
            "short_reason": return_model_short_result.get("reason", "disabled"),
            "long_reason": return_model_long_result.get("reason", "disabled"),
            "feature_cols": return_model_short_result.get("feature_cols", []),
        },
        # Legacy short keys kept for old commands.
        "ensemble_dl_weight": short_result["metrics"]["model"]["ensemble_dl_weight"],
        "ensemble_ml_weight": short_result["metrics"]["model"]["ensemble_ml_weight"],
        "enter_threshold": short_result["metrics"]["model"]["enter_threshold"],
        "threshold_objective": args.threshold_objective,
        "threshold_fee_rate": args.threshold_fee_rate,
        "calibration_method": args.calibration_method,
        "model_files": {
            "short_ml": short_ml_path.name,
            "short_tree": short_tree_path.name if short_result.get("tree_model") is not None else None,
            "short_deep": short_dl_path.name,
            "short_tcn": short_tcn_path.name if short_result.get("tcn_model") is not None else None,
            "short_stacker": short_stacker_path.name if short_result.get("stacker_model") is not None else None,
            "short_calibrator": short_calib_path.name if short_result["calibrator"] is not None else None,
            "long_ml": long_ml_path.name,
            "long_tree": long_tree_path.name if long_result.get("tree_model") is not None else None,
            "long_deep": long_dl_path.name,
            "long_tcn": long_tcn_path.name if long_result.get("tcn_model") is not None else None,
            "long_stacker": long_stacker_path.name if long_result.get("stacker_model") is not None else None,
            "long_calibrator": long_calib_path.name if long_result["calibrator"] is not None else None,
            "meta_filter": meta_model_path.name if meta_enabled else None,
            "regime_classifier": regime_classifier_path.name if regime_classifier_enabled else None,
            "return_model_short": return_model_short_path.name if bool(return_model_short_result.get("enabled")) else None,
            "return_model_long": return_model_long_path.name if bool(return_model_long_result.get("enabled")) else None,
            "legacy_ml": legacy_ml_path.name,
            "legacy_deep": legacy_dl_path.name,
        },
        "source": {
            "csv": args.csv,
            "market": args.market,
            "interval": args.interval,
            "limit": args.limit,
            "execution_ledger": args.execution_ledger,
        },
    }

    metrics = {
        "samples": {
            "total": int(n_rows),
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "model": {
            "threshold_objective": args.threshold_objective,
            "threshold_fee_rate": args.threshold_fee_rate,
            "threshold_min_trades": args.threshold_min_trades,
            "target_objective": args.target_objective,
            "utility_target_margin": args.utility_target_margin,
            "utility_borrow_rate_per_bar": args.utility_borrow_rate_per_bar,
            "calibration_method": args.calibration_method,
            "label_method": args.label_method,
            "tb_take_profit": args.tb_take_profit,
            "tb_stop_loss": args.tb_stop_loss,
            "multi_horizon_multipliers": multipliers,
            "split": split_info,
            "multi_timeframes": {
                "base_interval": args.interval,
                "aux_intervals_used": aux_intervals_used,
            },
            "meta_filter_enabled": meta_enabled,
            "stacker_enabled": bool(short_result.get("stacker_model") is not None and long_result.get("stacker_model") is not None),
            "conformal_enabled": bool(not args.disable_conformal_gate),
            "model_diversity_enabled": bool(not args.disable_model_diversity),
            "regime_router_enabled": bool(regime_router_cfg.get("enabled", False)),
            "regime_classifier_enabled": bool(regime_classifier_enabled),
            "return_models_enabled": bool(
                (return_model_short_result.get("enabled") is True)
                and (return_model_long_result.get("enabled") is True)
            ),
        },
        # Backward compatibility: default validation/test sections map to short direction.
        "validation": short_result["metrics"]["validation"],
        "test": short_result["metrics"]["test"],
        "short": short_result["metrics"],
        "long": long_result["metrics"],
        "meta_filter": meta_result.get("metrics", {}),
        "drift": {
            "feature_reference_count": int(len(feature_reference)),
            "threshold_default": float(args.drift_threshold),
        },
        "regime_router": regime_router_metrics,
        "regime_classifier": regime_classifier_result.get("metrics", {}),
        "return_models": {
            "short": return_model_short_result.get("metrics", {}),
            "long": return_model_long_result.get("metrics", {}),
            "short_reason": return_model_short_result.get("reason", "disabled"),
            "long_reason": return_model_long_result.get("reason", "disabled"),
        },
    }

    cfg_path = output_dir / "config.json"
    metrics_path = output_dir / "metrics.json"
    preds_path = output_dir / "test_predictions.csv"

    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    test_pred_df.to_csv(preds_path, index=False)

    print("Training complete")
    print(f"Rows: total={n_rows}, train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    print(
        "Purged split: "
        f"purge={split_info['purge_bars']} embargo={split_info['embargo_bars']} "
        f"train[0:{split_info['train_end']}) "
        f"val[{split_info['val_start']}:{split_info['val_end']}) "
        f"test[{split_info['test_start']}:{split_info['test_end']})"
    )
    print(f"Label method: {args.label_method}")
    print(f"Target objective: {args.target_objective}")
    print(f"Multi-timeframe aux used: {aux_intervals_used if aux_intervals_used else 'none'}")
    print(
        "Short weights: "
        f"dl={short_result['metrics']['model']['ensemble_dl_weight']:.3f}, "
        f"ml={short_result['metrics']['model']['ensemble_ml_weight']:.3f}, "
        f"threshold={short_result['metrics']['model']['enter_threshold']:.3f}"
    )
    print(
        "Long weights: "
        f"dl={long_result['metrics']['model']['ensemble_dl_weight']:.3f}, "
        f"ml={long_result['metrics']['model']['ensemble_ml_weight']:.3f}, "
        f"threshold={long_result['metrics']['model']['enter_threshold']:.3f}"
    )
    print(f"Short validation AUC: {short_result['metrics']['validation']['auc']}")
    print(f"Long validation AUC: {long_result['metrics']['validation']['auc']}")
    print(f"Short test AUC: {short_result['metrics']['test']['auc']}")
    print(f"Long test AUC: {long_result['metrics']['test']['auc']}")
    print(f"Meta filter enabled: {meta_enabled} ({meta_result.get('reason', 'n/a')})")
    print(
        "Regime router enabled: "
        f"{bool(regime_router_cfg.get('enabled', False))} "
        f"(trained={regime_router_metrics.get('trained_regimes', [])})"
    )
    print(
        "Regime classifier enabled: "
        f"{bool(regime_classifier_enabled)} "
        f"({regime_classifier_result.get('reason', 'n/a')})"
    )
    print(
        "Return models enabled: "
        f"short={bool(return_model_short_result.get('enabled'))} "
        f"long={bool(return_model_long_result.get('enabled'))}"
    )
    print(
        f"Saved: {short_ml_path}, {short_dl_path}, {long_ml_path}, {long_dl_path}, "
        f"{cfg_path}, {metrics_path}, {preds_path}"
    )


if __name__ == "__main__":
    main()
