from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REGIME_NAMES = ("trend_up", "trend_down", "high_vol", "range")


def compute_regime_labels(
    work: pd.DataFrame,
    *,
    vol_window: int,
    trend_window: int,
) -> pd.Series:
    close = pd.to_numeric(work["close"], errors="coerce")
    ret = close.pct_change()
    vol = ret.rolling(max(5, int(vol_window))).std()
    vol_ref = vol.rolling(max(40, int(vol_window) * 4)).quantile(0.75)
    ema_fast = close.ewm(span=max(6, int(trend_window) // 4), adjust=False).mean()
    ema_slow = close.ewm(span=max(12, int(trend_window)), adjust=False).mean()
    trend_strength = (ema_fast / ema_slow) - 1.0

    labels = np.full(len(work), "range", dtype=object)
    high_vol_mask = vol.notna() & vol_ref.notna() & (vol > vol_ref) & (vol > 0)
    labels[high_vol_mask.to_numpy()] = "high_vol"

    trend_up_mask = (~high_vol_mask) & trend_strength.notna() & (trend_strength > 0.004)
    trend_down_mask = (~high_vol_mask) & trend_strength.notna() & (trend_strength < -0.004)
    labels[trend_up_mask.to_numpy()] = "trend_up"
    labels[trend_down_mask.to_numpy()] = "trend_down"
    return pd.Series(labels, index=work.index, name="regime_label")


def _dataset_for_classifier(
    *,
    work: pd.DataFrame,
    feature_cols: Sequence[str],
    labels: pd.Series,
    indices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(indices) == 0:
        return np.empty((0, len(feature_cols)), dtype=float), np.empty((0,), dtype=object)

    frame = work.iloc[indices].copy()
    frame["regime_label"] = labels.iloc[indices].astype(str).to_numpy()
    cols = list(feature_cols)
    frame = frame.dropna(subset=cols + ["regime_label"])
    x = frame[cols].to_numpy(dtype=float)
    y = frame["regime_label"].to_numpy(dtype=object)
    return x, y


def _safe_log_loss_multiclass(y_true: np.ndarray, y_prob: np.ndarray, labels: List[str]) -> Optional[float]:
    if len(y_true) == 0:
        return None
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(log_loss(y_true, y_prob, labels=labels))
    except Exception:
        return None


def fit_regime_classifier(
    *,
    work: pd.DataFrame,
    feature_cols: Sequence[str],
    regime_labels: pd.Series,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    min_train_samples: int = 350,
    min_eval_samples: int = 100,
) -> Dict[str, object]:
    result: Dict[str, object] = {
        "enabled": False,
        "reason": "disabled",
        "model": None,
        "metrics": {},
    }

    x_train, y_train = _dataset_for_classifier(
        work=work,
        feature_cols=feature_cols,
        labels=regime_labels,
        indices=train_idx,
    )
    x_val, y_val = _dataset_for_classifier(
        work=work,
        feature_cols=feature_cols,
        labels=regime_labels,
        indices=val_idx,
    )
    x_test, y_test = _dataset_for_classifier(
        work=work,
        feature_cols=feature_cols,
        labels=regime_labels,
        indices=test_idx,
    )

    if len(x_train) < int(min_train_samples):
        result["reason"] = "insufficient_train_samples"
        result["metrics"] = {"train_samples": int(len(x_train))}
        return result
    if len(np.unique(y_train)) < 3:
        result["reason"] = "insufficient_regime_classes"
        result["metrics"] = {"train_unique_classes": int(len(np.unique(y_train)))}
        return result
    if len(x_val) < int(min_eval_samples) or len(x_test) < int(min_eval_samples):
        result["reason"] = "insufficient_eval_samples"
        result["metrics"] = {"val_samples": int(len(x_val)), "test_samples": int(len(x_test))}
        return result

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    multi_class="multinomial",
                    solver="lbfgs",
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)

    train_prob = model.predict_proba(x_train)
    val_prob = model.predict_proba(x_val)
    test_prob = model.predict_proba(x_test)

    train_pred = model.predict(x_train)
    val_pred = model.predict(x_val)
    test_pred = model.predict(x_test)

    classes = [str(c) for c in model.named_steps["clf"].classes_.tolist()]
    class_counts = {str(k): int(v) for k, v in pd.Series(y_train).value_counts().to_dict().items()}

    result["enabled"] = True
    result["reason"] = "ok"
    result["model"] = model
    result["metrics"] = {
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "test_samples": int(len(x_test)),
        "classes": classes,
        "class_counts_train": class_counts,
        "accuracy_train": float(accuracy_score(y_train, train_pred)),
        "accuracy_val": float(accuracy_score(y_val, val_pred)),
        "accuracy_test": float(accuracy_score(y_test, test_pred)),
        "log_loss_train": _safe_log_loss_multiclass(y_train, train_prob, classes),
        "log_loss_val": _safe_log_loss_multiclass(y_val, val_prob, classes),
        "log_loss_test": _safe_log_loss_multiclass(y_test, test_prob, classes),
    }
    return result


def predict_regime(
    *,
    model,
    feature_row: Dict[str, float],
    feature_cols: Sequence[str],
) -> Tuple[str, float]:
    x = np.asarray([[float(feature_row.get(c, 0.0)) for c in feature_cols]], dtype=float)
    probs = model.predict_proba(x)
    if probs.ndim != 2 or probs.shape[1] < 1:
        return "range", 0.0
    idx = int(np.argmax(probs[0]))
    labels = [str(c) for c in model.named_steps["clf"].classes_.tolist()]
    if idx >= len(labels):
        return "range", 0.0
    return str(labels[idx]), float(np.clip(probs[0, idx], 0.0, 1.0))
