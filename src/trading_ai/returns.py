from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

RETURN_FEATURE_COLS = [
    "p_short",
    "p_long",
    "p_ml_short",
    "p_dl_short",
    "p_ml_long",
    "p_dl_long",
    "short_edge",
    "long_edge",
    "prob_gap",
    "short_disagreement",
    "long_disagreement",
    "directional_conflict",
    "action_is_short",
]


def build_return_feature_row(
    *,
    p_short: float,
    p_long: float,
    p_ml_short: float,
    p_dl_short: float,
    p_ml_long: float,
    p_dl_long: float,
    short_threshold: float,
    long_threshold: float,
    action: str,
) -> Dict[str, float]:
    short_edge = float(p_short - short_threshold)
    long_edge = float(p_long - long_threshold)
    return {
        "p_short": float(p_short),
        "p_long": float(p_long),
        "p_ml_short": float(p_ml_short),
        "p_dl_short": float(p_dl_short),
        "p_ml_long": float(p_ml_long),
        "p_dl_long": float(p_dl_long),
        "short_edge": float(short_edge),
        "long_edge": float(long_edge),
        "prob_gap": float(abs(p_long - p_short)),
        "short_disagreement": float(abs(p_ml_short - p_dl_short)),
        "long_disagreement": float(abs(p_ml_long - p_dl_long)),
        "directional_conflict": float(max(0.0, p_short + p_long - 1.0)),
        "action_is_short": 1.0 if action == "short" else 0.0,
    }


def _build_training_frame(pred_df: pd.DataFrame, direction: str) -> pd.DataFrame:
    work = pred_df.copy()
    if direction == "short":
        if "tb_ret_short" in work.columns:
            target = pd.to_numeric(work["tb_ret_short"], errors="coerce")
        else:
            target = -pd.to_numeric(work["fwd_ret"], errors="coerce")
    else:
        if "tb_ret_long" in work.columns:
            target = pd.to_numeric(work["tb_ret_long"], errors="coerce")
        else:
            target = pd.to_numeric(work["fwd_ret"], errors="coerce")

    short_thr = pd.to_numeric(
        work.get("enter_threshold_short", pd.Series([0.6] * len(work), index=work.index)),
        errors="coerce",
    ).fillna(0.6)
    long_thr = pd.to_numeric(
        work.get("enter_threshold_long", pd.Series([0.6] * len(work), index=work.index)),
        errors="coerce",
    ).fillna(0.6)

    feature_rows = []
    for idx, row in enumerate(work.itertuples(index=False)):
        p_short = float(getattr(row, "p_short", np.nan))
        p_long = float(getattr(row, "p_long", np.nan))
        p_ml_short = float(getattr(row, "p_ml_short", np.nan))
        p_dl_short = float(getattr(row, "p_dl_short", np.nan))
        p_ml_long = float(getattr(row, "p_ml_long", np.nan))
        p_dl_long = float(getattr(row, "p_dl_long", np.nan))
        if not np.all(np.isfinite([p_short, p_long, p_ml_short, p_dl_short, p_ml_long, p_dl_long])):
            continue
        target_value = float(target.iloc[min(idx, len(target) - 1)])
        if not np.isfinite(target_value):
            continue
        f = build_return_feature_row(
            p_short=p_short,
            p_long=p_long,
            p_ml_short=p_ml_short,
            p_dl_short=p_dl_short,
            p_ml_long=p_ml_long,
            p_dl_long=p_dl_long,
            short_threshold=float(short_thr.iloc[min(idx, len(short_thr) - 1)]),
            long_threshold=float(long_thr.iloc[min(idx, len(long_thr) - 1)]),
            action=direction,
        )
        f["target_return"] = target_value
        feature_rows.append(f)

    feat_df = pd.DataFrame(feature_rows)
    if feat_df.empty:
        return feat_df
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).dropna(subset=RETURN_FEATURE_COLS + ["target_return"])
    return feat_df


def fit_return_model_bundle(
    *,
    train_pred_df: pd.DataFrame,
    test_pred_df: Optional[pd.DataFrame],
    direction: str,
    min_samples: int = 180,
) -> Dict[str, object]:
    result: Dict[str, object] = {
        "enabled": False,
        "reason": "disabled",
        "feature_cols": list(RETURN_FEATURE_COLS),
        "model": None,
        "metrics": {},
    }
    if direction not in {"short", "long"}:
        result["reason"] = "invalid_direction"
        return result

    train_df = _build_training_frame(train_pred_df, direction)
    if len(train_df) < int(min_samples):
        result["reason"] = "insufficient_train_samples"
        result["metrics"] = {"train_samples": int(len(train_df))}
        return result

    x_train = train_df[RETURN_FEATURE_COLS].to_numpy(dtype=float)
    y_train = train_df["target_return"].to_numpy(dtype=float)

    mean_model = GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=250,
        learning_rate=0.04,
        max_depth=3,
        subsample=0.9,
        random_state=42,
    )
    q10_model = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.10,
        n_estimators=250,
        learning_rate=0.04,
        max_depth=3,
        subsample=0.9,
        random_state=42,
    )
    q50_model = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.50,
        n_estimators=250,
        learning_rate=0.04,
        max_depth=3,
        subsample=0.9,
        random_state=42,
    )
    q90_model = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.90,
        n_estimators=250,
        learning_rate=0.04,
        max_depth=3,
        subsample=0.9,
        random_state=42,
    )

    mean_model.fit(x_train, y_train)
    q10_model.fit(x_train, y_train)
    q50_model.fit(x_train, y_train)
    q90_model.fit(x_train, y_train)

    metrics = {
        "train_samples": int(len(train_df)),
        "target_mean": float(np.mean(y_train)),
        "target_std": float(np.std(y_train)),
    }

    if isinstance(test_pred_df, pd.DataFrame) and len(test_pred_df):
        test_df = _build_training_frame(test_pred_df, direction)
        if len(test_df):
            x_test = test_df[RETURN_FEATURE_COLS].to_numpy(dtype=float)
            y_test = test_df["target_return"].to_numpy(dtype=float)
            y_hat = mean_model.predict(x_test)
            q10_hat = q10_model.predict(x_test)
            q90_hat = q90_model.predict(x_test)
            in_band = np.mean((y_test >= q10_hat) & (y_test <= q90_hat))
            metrics.update(
                {
                    "test_samples": int(len(test_df)),
                    "test_mae_mean": float(mean_absolute_error(y_test, y_hat)),
                    "test_q10_q90_coverage": float(in_band),
                }
            )

    result["enabled"] = True
    result["reason"] = "ok"
    result["metrics"] = metrics
    result["model"] = {
        "feature_cols": list(RETURN_FEATURE_COLS),
        "mean": mean_model,
        "q10": q10_model,
        "q50": q50_model,
        "q90": q90_model,
    }
    return result


def predict_return_distribution(bundle: Dict[str, object], feature_row: Dict[str, float]) -> Dict[str, float]:
    model = bundle if isinstance(bundle, dict) else None
    if model is None:
        return {"mean": 0.0, "q10": 0.0, "q50": 0.0, "q90": 0.0}

    feature_cols = model.get("feature_cols", RETURN_FEATURE_COLS)
    x = np.asarray([[float(feature_row.get(c, 0.0)) for c in feature_cols]], dtype=float)
    mean_model = model.get("mean")
    q10_model = model.get("q10")
    q50_model = model.get("q50")
    q90_model = model.get("q90")

    if not all([mean_model, q10_model, q50_model, q90_model]):
        return {"mean": 0.0, "q10": 0.0, "q50": 0.0, "q90": 0.0}

    mean = float(mean_model.predict(x)[0])
    q10 = float(q10_model.predict(x)[0])
    q50 = float(q50_model.predict(x)[0])
    q90 = float(q90_model.predict(x)[0])
    low = min(q10, q50, q90, mean)
    high = max(q10, q50, q90, mean)
    q10 = float(np.clip(q10, low, high))
    q50 = float(np.clip(q50, low, high))
    q90 = float(np.clip(q90, low, high))
    return {"mean": mean, "q10": q10, "q50": q50, "q90": q90}
