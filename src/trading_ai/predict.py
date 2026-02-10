from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from trading_ai.models import DeepShortModel, DeepTemporalCNNModel, MLShortModel, TreeShortModel, build_sequences
from trading_ai.multi_timeframe import (
    build_multi_timeframe_features,
    load_candle_frames,
    parse_aux_intervals,
)

try:
    import joblib
except Exception:  # pragma: no cover - fallback if unavailable
    joblib = None


STACKER_FEATURE_COLS_DEFAULT = [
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict latest short/long probabilities")

    parser.add_argument("--model-dir", type=str, default="models")

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=str, help="Path to local OHLCV CSV")
    src.add_argument("--market", type=str, help="Bitvavo market, e.g. BTC-EUR")

    parser.add_argument("--interval", type=str, default="5m")
    parser.add_argument("--limit", type=int, default=600)
    parser.add_argument(
        "--aux-intervals",
        type=str,
        default=None,
        help="Optional auxiliary intervals override. Defaults to config multi-timeframes.",
    )

    parser.add_argument("--short-threshold", type=float, default=None)
    parser.add_argument("--long-threshold", type=float, default=None)
    parser.add_argument("--mc-samples", type=int, default=0, help="If >0, estimate deep uncertainty via MC-dropout")
    parser.add_argument("--save-csv", type=str, default=None, help="Optional path to save full prediction table")
    return parser.parse_args()


def _load_calibrator(model_dir: Path, filename: Optional[str]):
    if not filename:
        return None
    if joblib is None:
        return None
    path = model_dir / filename
    if not path.exists():
        return None
    return joblib.load(path)


def _apply_calibrator(calibrator, p: np.ndarray) -> np.ndarray:
    if calibrator is None:
        return p.astype(float)
    return np.asarray(calibrator.transform(p.astype(float)), dtype=float)


def _direction_weights(config: dict, direction: str) -> tuple[float, float]:
    if direction in config and isinstance(config[direction], dict):
        d = config[direction]
        if "ensemble_dl_weight" in d and "ensemble_ml_weight" in d:
            return float(d["ensemble_dl_weight"]), float(d["ensemble_ml_weight"])
    return float(config.get("ensemble_dl_weight", 0.5)), float(config.get("ensemble_ml_weight", 0.5))


def _stacker_feature_row(
    *,
    p_ml: float,
    p_dl: float,
    p_base: float,
    p_ml_lr: float,
    p_ml_tree: float,
    p_dl_lstm: float,
    p_dl_tcn: float,
    feature_cols: list[str],
) -> np.ndarray:
    vals = {
        "p_ml": float(p_ml),
        "p_dl": float(p_dl),
        "p_base": float(p_base),
        "p_ml_lr": float(p_ml_lr),
        "p_ml_tree": float(p_ml_tree),
        "p_dl_lstm": float(p_dl_lstm),
        "p_dl_tcn": float(p_dl_tcn),
        "gap_ml_tree": float(abs(p_ml_lr - p_ml_tree)),
        "gap_dl_tcn": float(abs(p_dl_lstm - p_dl_tcn)),
        "gap_base_ml": float(abs(p_base - p_ml)),
        "gap_base_dl": float(abs(p_base - p_dl)),
    }
    return np.asarray([[float(vals.get(c, 0.0)) for c in feature_cols]], dtype=float)


def _predict_direction(
    x: np.ndarray,
    seq_x: np.ndarray,
    seq_rows: np.ndarray,
    ml_model: MLShortModel,
    tree_model: Optional[TreeShortModel],
    deep_model: DeepShortModel,
    tcn_model: Optional[DeepTemporalCNNModel],
    w_dl: float,
    w_ml: float,
    calibrator,
    stacker_model,
    stacker_feature_cols: list[str],
    mc_samples: int,
) -> dict:
    p_ml_lr_all = ml_model.predict_proba(x)
    if tree_model is not None:
        p_ml_tree_all = tree_model.predict_proba(x)
        p_ml_all = 0.5 * (p_ml_lr_all + p_ml_tree_all)
    else:
        p_ml_tree_all = p_ml_lr_all
        p_ml_all = p_ml_lr_all

    p_dl_lstm_seq = deep_model.predict_proba(seq_x)
    dl_by_row = {int(r): float(p) for r, p in zip(seq_rows, p_dl_lstm_seq)}
    if tcn_model is not None:
        p_dl_tcn_seq = tcn_model.predict_proba(seq_x)
        tcn_by_row = {int(r): float(p) for r, p in zip(seq_rows, p_dl_tcn_seq)}
    else:
        tcn_by_row = {}

    if mc_samples > 0:
        _, p_dl_mc_std = deep_model.predict_proba_mc(seq_x, n_samples=mc_samples)
        dl_mc_std_by_row = {int(r): float(s) for r, s in zip(seq_rows, p_dl_mc_std)}
        if tcn_model is not None:
            _, p_tcn_mc_std = tcn_model.predict_proba_mc(seq_x, n_samples=mc_samples)
            tcn_mc_std_by_row = {int(r): float(s) for r, s in zip(seq_rows, p_tcn_mc_std)}
        else:
            tcn_mc_std_by_row = {}
    else:
        dl_mc_std_by_row = {}
        tcn_mc_std_by_row = {}

    records = []
    for row_idx in range(len(x)):
        if row_idx not in dl_by_row:
            continue
        p_ml = float(p_ml_all[row_idx])
        p_dl_lstm = float(dl_by_row[row_idx])
        p_dl_tcn = float(tcn_by_row.get(row_idx, p_dl_lstm))
        p_dl = 0.5 * (p_dl_lstm + p_dl_tcn) if tcn_model is not None else p_dl_lstm
        p_raw = float(w_dl * p_dl + w_ml * p_ml)
        p_base = float(_apply_calibrator(calibrator, np.asarray([p_raw], dtype=float))[0])
        p_final = p_base
        stacker_used = 0
        if stacker_model is not None and stacker_feature_cols:
            try:
                x_stacker = _stacker_feature_row(
                    p_ml=p_ml,
                    p_dl=p_dl,
                    p_base=p_base,
                    p_ml_lr=float(p_ml_lr_all[row_idx]),
                    p_ml_tree=float(p_ml_tree_all[row_idx]),
                    p_dl_lstm=p_dl_lstm,
                    p_dl_tcn=p_dl_tcn,
                    feature_cols=stacker_feature_cols,
                )
                if np.isfinite(x_stacker).all():
                    proba = stacker_model.predict_proba(x_stacker)
                    if np.ndim(proba) == 2 and np.shape(proba)[1] >= 2:
                        p_final = float(np.clip(proba[0, 1], 0.0, 1.0))
                        stacker_used = 1
            except Exception:
                p_final = p_base
                stacker_used = 0
        if mc_samples > 0:
            mc_std = float(dl_mc_std_by_row.get(row_idx, 0.0))
            if tcn_model is not None:
                mc_std = 0.5 * (mc_std + float(tcn_mc_std_by_row.get(row_idx, 0.0)))
        else:
            mc_std = 0.0
        records.append(
            {
                "row_index": row_idx,
                "p_ml": p_ml,
                "p_dl": p_dl,
                "p_raw": p_raw,
                "p_base": p_base,
                "p": p_final,
                "stacker_used": int(stacker_used),
                "dl_mc_std": float(mc_std),
            }
        )

    return {r["row_index"]: r for r in records}


def main() -> None:
    args = _parse_args()

    model_dir = Path(args.model_dir)
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    model_files = config.get("model_files", {})
    stacker_cfg = config.get("stacker", {}) if isinstance(config.get("stacker"), dict) else {}
    stacker_feature_cols = stacker_cfg.get("feature_cols", STACKER_FEATURE_COLS_DEFAULT)
    if not isinstance(stacker_feature_cols, list) or not stacker_feature_cols:
        stacker_feature_cols = list(STACKER_FEATURE_COLS_DEFAULT)

    short_ml_path = model_dir / (model_files.get("short_ml") or "ml_model.joblib")
    short_tree_name = model_files.get("short_tree")
    short_tree_path = model_dir / str(short_tree_name) if short_tree_name else None
    short_dl_path = model_dir / (model_files.get("short_deep") or "deep_model.pt")
    short_tcn_name = model_files.get("short_tcn")
    short_tcn_path = model_dir / str(short_tcn_name) if short_tcn_name else None
    short_stacker_name = model_files.get("short_stacker")
    short_stacker_path = model_dir / str(short_stacker_name) if short_stacker_name else None
    if not short_ml_path.exists() or not short_dl_path.exists():
        short_ml_path = model_dir / "ml_model.joblib"
        short_dl_path = model_dir / "deep_model.pt"

    if not short_ml_path.exists() or not short_dl_path.exists():
        raise FileNotFoundError("Missing short model artifacts")

    long_ml_path = model_dir / (model_files.get("long_ml") or "long_ml_model.joblib")
    long_tree_name = model_files.get("long_tree")
    long_tree_path = model_dir / str(long_tree_name) if long_tree_name else None
    long_dl_path = model_dir / (model_files.get("long_deep") or "long_deep_model.pt")
    long_tcn_name = model_files.get("long_tcn")
    long_tcn_path = model_dir / str(long_tcn_name) if long_tcn_name else None
    long_stacker_name = model_files.get("long_stacker")
    long_stacker_path = model_dir / str(long_stacker_name) if long_stacker_name else None
    long_available = long_ml_path.exists() and long_dl_path.exists()

    short_calibrator = _load_calibrator(model_dir, model_files.get("short_calibrator"))
    long_calibrator = _load_calibrator(model_dir, model_files.get("long_calibrator"))
    short_stacker = (
        joblib.load(short_stacker_path) if joblib is not None and short_stacker_path is not None and short_stacker_path.exists() else None
    )
    long_stacker = (
        joblib.load(long_stacker_path) if joblib is not None and long_stacker_path is not None and long_stacker_path.exists() else None
    )

    feature_cols = config["feature_cols"]
    seq_len = int(config["seq_len"])
    short_threshold = (
        float(args.short_threshold)
        if args.short_threshold is not None
        else float(config.get("short", {}).get("enter_threshold", config.get("enter_threshold", 0.6)))
    )
    long_threshold = (
        float(args.long_threshold)
        if args.long_threshold is not None
        else float(config.get("long", {}).get("enter_threshold", max(0.05, min(0.95, 1.0 - short_threshold))))
    )

    mtf_cfg = config.get("multi_timeframes", {}) if isinstance(config.get("multi_timeframes"), dict) else {}
    base_interval = str(mtf_cfg.get("base_interval", args.interval))
    default_aux = mtf_cfg.get("aux_intervals_used", [])
    if isinstance(default_aux, list):
        default_aux_raw = ",".join(str(v) for v in default_aux)
    else:
        default_aux_raw = str(default_aux or "")

    aux_raw = args.aux_intervals if args.aux_intervals is not None else default_aux_raw
    aux_intervals = parse_aux_intervals(aux_raw, base_interval)

    candle_frames = load_candle_frames(
        csv_path=args.csv,
        market=args.market,
        base_interval=base_interval,
        aux_intervals=aux_intervals,
        base_limit=args.limit,
    )
    feat_df, _, aux_used = build_multi_timeframe_features(
        candle_frames,
        base_interval=base_interval,
    )

    missing = [c for c in feature_cols if c not in feat_df.columns]
    if missing:
        raise ValueError(f"Missing features at prediction time: {missing}")

    work = feat_df[["timestamp", "close", *feature_cols]].copy().dropna().reset_index(drop=True)
    if len(work) < seq_len:
        raise ValueError(f"Not enough rows after feature prep ({len(work)}). Need at least seq_len={seq_len}")

    x = work[feature_cols].to_numpy(dtype=np.float32)

    dummy_y = np.zeros(len(x), dtype=np.float32)
    seq_x, _, seq_rows = build_sequences(x, dummy_y, seq_len=seq_len)

    short_ml_model = MLShortModel.load(str(short_ml_path))
    short_tree_model = TreeShortModel.load(str(short_tree_path)) if short_tree_path is not None and short_tree_path.exists() else None
    short_deep_model = DeepShortModel.load(str(short_dl_path))
    short_tcn_model = (
        DeepTemporalCNNModel.load(str(short_tcn_path))
        if short_tcn_path is not None and short_tcn_path.exists()
        else None
    )

    short_w_dl, short_w_ml = _direction_weights(config, "short")
    short_pred = _predict_direction(
        x=x,
        seq_x=seq_x,
        seq_rows=seq_rows,
        ml_model=short_ml_model,
        tree_model=short_tree_model,
        deep_model=short_deep_model,
        tcn_model=short_tcn_model,
        w_dl=short_w_dl,
        w_ml=short_w_ml,
        calibrator=short_calibrator,
        stacker_model=short_stacker,
        stacker_feature_cols=[str(c) for c in stacker_feature_cols],
        mc_samples=args.mc_samples,
    )

    if long_available:
        long_ml_model = MLShortModel.load(str(long_ml_path))
        long_tree_model = TreeShortModel.load(str(long_tree_path)) if long_tree_path is not None and long_tree_path.exists() else None
        long_deep_model = DeepShortModel.load(str(long_dl_path))
        long_tcn_model = (
            DeepTemporalCNNModel.load(str(long_tcn_path))
            if long_tcn_path is not None and long_tcn_path.exists()
            else None
        )
        long_w_dl, long_w_ml = _direction_weights(config, "long")
        long_pred = _predict_direction(
            x=x,
            seq_x=seq_x,
            seq_rows=seq_rows,
            ml_model=long_ml_model,
            tree_model=long_tree_model,
            deep_model=long_deep_model,
            tcn_model=long_tcn_model,
            w_dl=long_w_dl,
            w_ml=long_w_ml,
            calibrator=long_calibrator,
            stacker_model=long_stacker,
            stacker_feature_cols=[str(c) for c in stacker_feature_cols],
            mc_samples=args.mc_samples,
        )
    else:
        long_pred = {}

    records = []
    for row_idx in range(len(work)):
        if row_idx not in short_pred:
            continue
        s = short_pred[row_idx]
        if row_idx in long_pred:
            l = long_pred[row_idx]
            p_long = float(l["p"])
            p_long_base = float(l["p_base"])
            long_std = float(l["dl_mc_std"])
            long_stacker_used = int(l.get("stacker_used", 0))
        else:
            p_long = float(np.clip(1.0 - s["p"], 0.0, 1.0))
            p_long_base = float(np.clip(1.0 - s["p_base"], 0.0, 1.0))
            long_std = float(s["dl_mc_std"])
            long_stacker_used = 0

        p_short = float(s["p"])
        p_short_base = float(s["p_base"])

        short_signal = int(p_short >= short_threshold)
        long_signal = int(p_long >= long_threshold)

        action = "hold"
        if short_signal and long_signal:
            short_edge = p_short - short_threshold
            long_edge = p_long - long_threshold
            action = "short" if short_edge >= long_edge else "long"
        elif short_signal:
            action = "short"
        elif long_signal:
            action = "long"

        records.append(
            {
                "timestamp": str(work.loc[row_idx, "timestamp"]),
                "close": float(work.loc[row_idx, "close"]),
                "p_short": p_short,
                "p_long": p_long,
                "p_short_base": p_short_base,
                "p_long_base": p_long_base,
                "short_threshold": short_threshold,
                "long_threshold": long_threshold,
                "short_signal": short_signal,
                "long_signal": long_signal,
                "action": action,
                "short_dl_mc_std": float(s["dl_mc_std"]),
                "long_dl_mc_std": long_std,
                "short_stacker_used": int(s.get("stacker_used", 0)),
                "long_stacker_used": int(long_stacker_used),
            }
        )

    if not records:
        raise RuntimeError("No rows produced with both ML and DL predictions")

    out = pd.DataFrame(records)

    if args.save_csv:
        save_path = Path(args.save_csv)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(save_path, index=False)
        print(f"Saved predictions to {save_path}")

    last = out.iloc[-1]
    print("Latest signal")
    print(f"timestamp: {last['timestamp']}")
    print(f"close: {last['close']:.4f}")
    print(f"p_short: {last['p_short']:.4f}")
    print(f"p_long: {last['p_long']:.4f}")
    print(f"p_short_base: {last['p_short_base']:.4f}")
    print(f"p_long_base: {last['p_long_base']:.4f}")
    print(f"short_threshold: {last['short_threshold']:.4f}")
    print(f"long_threshold: {last['long_threshold']:.4f}")
    print(f"aux_timeframes_used: {aux_used if aux_used else 'none'}")
    print(f"action: {last['action']}")
    print(f"short_stacker_used: {int(last['short_stacker_used'])}")
    print(f"long_stacker_used: {int(last['long_stacker_used'])}")
    if args.mc_samples > 0:
        print(f"short_dl_mc_std: {last['short_dl_mc_std']:.6f}")
        print(f"long_dl_mc_std: {last['long_dl_mc_std']:.6f}")


if __name__ == "__main__":
    main()
