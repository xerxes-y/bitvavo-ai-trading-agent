from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from trading_ai.bitvavo import BitvavoClient
from trading_ai.event_filter import build_event_risk_snapshot
from trading_ai.microstructure import compute_order_book_features, compute_trade_flow_features
from trading_ai.models import DeepShortModel, DeepTemporalCNNModel, MLShortModel, TreeShortModel, build_sequences
from trading_ai.multi_timeframe import (
    build_multi_timeframe_features,
    load_candle_frames,
    parse_aux_intervals,
)
from trading_ai.regime import predict_regime
from trading_ai.returns import build_return_feature_row, predict_return_distribution

try:
    import joblib
except Exception:  # pragma: no cover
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


@dataclass
class AdviceResult:
    timestamp: str
    market_price: float
    horizon_bars: int
    short_probability: float
    long_probability: float
    long_proxy_probability: float
    short_threshold: float
    long_threshold: float
    regime: str
    regime_source: str
    regime_confidence: float
    model_regime_used: str
    regime_risk_multiplier: float
    action: str
    order_action: str
    decision_reason: str
    confidence: float
    account_balance_eur: float
    risk_budget_eur: float
    leverage: float
    stop_loss: float
    fee_rate: float
    slippage_rate: float
    borrow_rate_per_bar: float
    expected_hold_bars: int
    round_trip_cost_rate: float
    short_borrow_cost_rate: float
    min_net_edge: float
    expected_gross_return_short: float
    expected_gross_return_short_q10: float
    expected_gross_return_short_q50: float
    expected_gross_return_short_q90: float
    expected_net_return_short: float
    expected_gross_return_long: float
    expected_gross_return_long_q10: float
    expected_gross_return_long_q50: float
    expected_gross_return_long_q90: float
    expected_net_return_long: float
    expected_net_return_selected: float
    expected_net_return_short_h1: float
    expected_net_return_long_h1: float
    horizon_alignment_score: float
    horizon_blocked: bool
    short_model_disagreement: float
    long_model_disagreement: float
    short_mc_std: float
    long_mc_std: float
    probability_gap: float
    uncertainty_score: float
    uncertainty_blocked: bool
    conformal_enabled: bool
    conformal_blocked: bool
    conformal_alpha: float
    conformal_quantile_short: float
    conformal_quantile_long: float
    conformal_short_lower: float
    conformal_short_upper: float
    conformal_long_lower: float
    conformal_long_upper: float
    tail_risk_blocked: bool
    max_uncertainty: float
    min_direction_separation: float
    meta_filter_enabled: bool
    meta_trade_probability: float
    meta_trade_threshold: float
    meta_trade_allowed: bool
    drift_score: float
    drift_flag: bool
    drift_threshold: float
    microstructure_available: bool
    orderbook_spread_rate: float
    orderbook_imbalance: float
    orderbook_top_imbalance: float
    orderbook_weighted_pressure: float
    flow_imbalance: float
    flow_price_trend: float
    microstructure_blocked: bool
    event_feed_available: bool
    event_risk_score: float
    event_blocked: bool
    event_source: str
    news_source: str
    next_event_name: str
    minutes_to_next_event: float
    next_event_importance: int
    macro_risk_score: float
    news_risk_score: float
    top_news_title: str
    news_count_recent: int
    long_model_available: bool
    recommended_margin_eur: float
    recommended_notional_eur: float
    max_loss_if_stop_eur: float
    estimated_horizon_return: float
    estimated_horizon_price: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate fee-aware BTC short/long/hold advice")

    parser.add_argument("--model-dir", type=str, default="models")

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=str, help="Path to local OHLCV CSV")
    src.add_argument("--market", type=str, help="Bitvavo market, e.g. BTC-EUR")

    parser.add_argument("--interval", type=str, default="5m")
    parser.add_argument("--limit", type=int, default=700)
    parser.add_argument(
        "--aux-intervals",
        type=str,
        default=None,
        help="Optional auxiliary intervals override. Defaults to trained config.",
    )

    parser.add_argument("--short-threshold", type=float, default=None)
    parser.add_argument("--long-threshold", type=float, default=None)

    parser.add_argument("--account-balance", type=float, default=10000.0)
    parser.add_argument("--risk-per-trade", type=float, default=0.01)
    parser.add_argument("--stop-loss", type=float, default=0.01)
    parser.add_argument("--leverage", type=float, default=1.0)
    parser.add_argument("--max-margin-fraction", type=float, default=0.30)

    parser.add_argument("--fee-rate", type=float, default=0.001, help="Per-side fee fraction")
    parser.add_argument("--slippage-rate", type=float, default=0.0003, help="Per-side slippage fraction")
    parser.add_argument(
        "--borrow-rate-per-bar",
        type=float,
        default=0.0,
        help="Short borrow/funding cost fraction charged per bar",
    )
    parser.add_argument(
        "--expected-hold-bars",
        type=int,
        default=None,
        help="Expected bars in trade for cost modeling (defaults to horizon_bars)",
    )
    parser.add_argument(
        "--min-net-edge",
        type=float,
        default=0.0005,
        help="Minimum expected net return required to open a trade",
    )
    parser.add_argument(
        "--edge-scale-at",
        type=float,
        default=0.01,
        help="Expected net return where edge confidence saturates at 1",
    )

    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--max-uncertainty", type=float, default=0.45)
    parser.add_argument("--min-direction-separation", type=float, default=0.05)
    parser.add_argument("--disable-conformal-gate", action="store_true")

    parser.add_argument(
        "--regime-vol-window",
        type=int,
        default=48,
        help="Rolling window used for volatility regime estimation",
    )
    parser.add_argument(
        "--regime-trend-window",
        type=int,
        default=96,
        help="Rolling window used for trend regime estimation",
    )

    parser.add_argument(
        "--require-horizon-agreement",
        action="store_true",
        default=True,
        help="Require multi-horizon directional agreement before trading",
    )
    parser.add_argument(
        "--min-horizon-consensus",
        type=float,
        default=0.67,
        help="Minimum fraction of horizons that must agree with selected direction",
    )

    parser.add_argument(
        "--dynamic-sizing",
        action="store_true",
        default=True,
        help="Enable edge/uncertainty/regime adjusted position sizing",
    )
    parser.add_argument(
        "--min-size-fraction",
        type=float,
        default=0.10,
        help="Minimum fraction of margin cap when a trade is allowed",
    )

    parser.add_argument("--disable-meta-filter", action="store_true")
    parser.add_argument("--meta-min-confidence", type=float, default=None)
    parser.add_argument(
        "--drift-threshold",
        type=float,
        default=None,
        help="Normalized drift score threshold override (0..1).",
    )
    parser.add_argument("--allow-trade-under-drift", action="store_true")
    parser.add_argument("--disable-microstructure-filter", action="store_true")
    parser.add_argument("--orderbook-depth", type=int, default=25)
    parser.add_argument("--trades-limit", type=int, default=120)
    parser.add_argument("--orderbook-imbalance-threshold", type=float, default=0.12)
    parser.add_argument("--flow-imbalance-threshold", type=float, default=0.08)
    parser.add_argument("--disable-event-filter", action="store_true")
    parser.add_argument(
        "--event-provider",
        choices=["none", "tradingeconomics"],
        default="tradingeconomics",
    )
    parser.add_argument("--event-api-key", type=str, default="guest:guest")
    parser.add_argument("--event-countries", type=str, default="United States,Euro Area")
    parser.add_argument("--event-importance-threshold", type=int, default=2)
    parser.add_argument("--event-block-before-minutes", type=int, default=90)
    parser.add_argument("--event-block-after-minutes", type=int, default=60)
    parser.add_argument("--event-block-threshold", type=float, default=0.85)
    parser.add_argument(
        "--news-provider",
        choices=["none", "cryptocompare"],
        default="cryptocompare",
    )
    parser.add_argument("--news-lookback-minutes", type=int, default=120)
    parser.add_argument("--news-block-threshold", type=float, default=0.85)
    parser.add_argument("--news-keywords", type=str, default=None)
    parser.add_argument("--event-timeout-sec", type=int, default=8)
    parser.add_argument("--allow-trade-under-event-risk", action="store_true")

    parser.add_argument(
        "--calibration-csv",
        type=str,
        default=None,
        help="Optional path with historical probabilities and fwd_ret for expected-return calibration",
    )
    parser.add_argument("--json", action="store_true", help="Print as JSON")
    parser.add_argument("--save-json", type=str, default=None)

    return parser.parse_args()


def _load_feature_source(args: argparse.Namespace, config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    mtf_cfg = config.get("multi_timeframes", {}) if isinstance(config.get("multi_timeframes"), dict) else {}
    base_interval = str(mtf_cfg.get("base_interval", args.interval))

    default_aux = mtf_cfg.get("aux_intervals_used", [])
    if isinstance(default_aux, list):
        default_aux_raw = ",".join(str(v) for v in default_aux)
    else:
        default_aux_raw = str(default_aux or "")

    aux_raw = args.aux_intervals if args.aux_intervals is not None else default_aux_raw
    aux_intervals = parse_aux_intervals(aux_raw, base_interval)

    frames = load_candle_frames(
        csv_path=args.csv,
        market=args.market,
        base_interval=base_interval,
        aux_intervals=aux_intervals,
        base_limit=args.limit,
    )
    feat_df, _, aux_used = build_multi_timeframe_features(frames, base_interval=base_interval)
    base_candles = frames[base_interval].copy()
    return base_candles, feat_df, aux_used


def _load_calibrator(model_dir: Path, filename: Optional[str]):
    if not filename or joblib is None:
        return None
    p = model_dir / filename
    if not p.exists():
        return None
    return joblib.load(p)


def _apply_calibrator(calibrator, probs: np.ndarray) -> np.ndarray:
    if calibrator is None:
        return probs.astype(float)
    return np.asarray(calibrator.transform(probs.astype(float)), dtype=float)


def _load_joblib_artifact(path: Path):
    if joblib is None:
        return None
    if not path.exists():
        return None
    return joblib.load(path)


def _load_models(model_dir: Path) -> Tuple[Dict, Dict[str, object]]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing model config: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    model_files = config.get("model_files", {})
    stacker_cfg = config.get("stacker", {}) if isinstance(config.get("stacker"), dict) else {}
    stacker_feature_cols = stacker_cfg.get("feature_cols", STACKER_FEATURE_COLS_DEFAULT)
    if not isinstance(stacker_feature_cols, list) or not stacker_feature_cols:
        stacker_feature_cols = list(STACKER_FEATURE_COLS_DEFAULT)

    short_ml = model_dir / (model_files.get("short_ml") or "ml_model.joblib")
    short_deep = model_dir / (model_files.get("short_deep") or "deep_model.pt")
    if not short_ml.exists() or not short_deep.exists():
        short_ml = model_dir / "ml_model.joblib"
        short_deep = model_dir / "deep_model.pt"
    if not short_ml.exists() or not short_deep.exists():
        raise FileNotFoundError("Missing short model artifacts")

    short_tree_name = model_files.get("short_tree")
    short_tree = model_dir / str(short_tree_name) if short_tree_name else None
    if short_tree is not None and not short_tree.exists():
        short_tree = None

    short_tcn_name = model_files.get("short_tcn")
    short_tcn = model_dir / str(short_tcn_name) if short_tcn_name else None
    if short_tcn is not None and not short_tcn.exists():
        short_tcn = None

    long_ml = model_dir / (model_files.get("long_ml") or "long_ml_model.joblib")
    long_tree_name = model_files.get("long_tree")
    long_tree = model_dir / str(long_tree_name) if long_tree_name else None
    long_deep = model_dir / (model_files.get("long_deep") or "long_deep_model.pt")
    long_tcn_name = model_files.get("long_tcn")
    long_tcn = model_dir / str(long_tcn_name) if long_tcn_name else None
    long_available = long_ml.exists() and long_deep.exists()
    if long_tree is not None and not long_tree.exists():
        long_tree = None
    if long_tcn is not None and not long_tcn.exists():
        long_tcn = None

    meta_file = model_files.get("meta_filter")
    short_stacker_file = model_files.get("short_stacker")
    long_stacker_file = model_files.get("long_stacker")
    regime_classifier_cfg = config.get("regime_classifier", {}) if isinstance(config.get("regime_classifier"), dict) else {}
    regime_classifier_file = model_files.get("regime_classifier") or regime_classifier_cfg.get("model_file")
    return_short_file = model_files.get("return_model_short")
    return_long_file = model_files.get("return_model_long")

    models: Dict[str, object] = {
        "short_ml": MLShortModel.load(str(short_ml)),
        "short_tree": TreeShortModel.load(str(short_tree)) if short_tree is not None else None,
        "short_deep": DeepShortModel.load(str(short_deep)),
        "short_tcn": DeepTemporalCNNModel.load(str(short_tcn)) if short_tcn is not None else None,
        "short_calibrator": _load_calibrator(model_dir, model_files.get("short_calibrator")),
        "short_stacker": _load_joblib_artifact(model_dir / str(short_stacker_file)) if short_stacker_file else None,
        "long_available": long_available,
        "long_ml": None,
        "long_tree": None,
        "long_deep": None,
        "long_tcn": None,
        "long_calibrator": None,
        "long_stacker": None,
        "stacker_feature_cols": [str(c) for c in stacker_feature_cols],
        "meta_filter": _load_joblib_artifact(model_dir / str(meta_file)) if meta_file else None,
        "regime_classifier": (
            _load_joblib_artifact(model_dir / str(regime_classifier_file)) if regime_classifier_file else None
        ),
        "return_model_short": _load_joblib_artifact(model_dir / str(return_short_file)) if return_short_file else None,
        "return_model_long": _load_joblib_artifact(model_dir / str(return_long_file)) if return_long_file else None,
        "regime_models": {},
        "regime_router_enabled": False,
    }

    if long_available:
        models["long_ml"] = MLShortModel.load(str(long_ml))
        models["long_tree"] = TreeShortModel.load(str(long_tree)) if long_tree is not None else None
        models["long_deep"] = DeepShortModel.load(str(long_deep))
        models["long_tcn"] = DeepTemporalCNNModel.load(str(long_tcn)) if long_tcn is not None else None
        models["long_calibrator"] = _load_calibrator(model_dir, model_files.get("long_calibrator"))
        models["long_stacker"] = _load_joblib_artifact(model_dir / str(long_stacker_file)) if long_stacker_file else None

    regime_router_cfg = config.get("regime_router", {}) if isinstance(config.get("regime_router"), dict) else {}
    regimes_cfg = regime_router_cfg.get("regimes", {}) if isinstance(regime_router_cfg.get("regimes"), dict) else {}
    regime_models: Dict[str, Dict[str, object]] = {}

    for regime_name, rcfg in regimes_cfg.items():
        if not isinstance(rcfg, dict):
            continue
        files = rcfg.get("model_files", {}) if isinstance(rcfg.get("model_files"), dict) else {}
        short_ml_name = files.get("short_ml")
        short_tree_name = files.get("short_tree")
        short_deep_name = files.get("short_deep")
        short_tcn_name = files.get("short_tcn")
        long_ml_name = files.get("long_ml")
        long_tree_name = files.get("long_tree")
        long_deep_name = files.get("long_deep")
        long_tcn_name = files.get("long_tcn")
        short_stacker_name = files.get("short_stacker")
        long_stacker_name = files.get("long_stacker")
        if not short_ml_name or not short_deep_name or not long_ml_name or not long_deep_name:
            continue

        short_ml_path = model_dir / str(short_ml_name)
        short_tree_path = model_dir / str(short_tree_name) if short_tree_name else None
        short_deep_path = model_dir / str(short_deep_name)
        short_tcn_path = model_dir / str(short_tcn_name) if short_tcn_name else None
        long_ml_path = model_dir / str(long_ml_name)
        long_tree_path = model_dir / str(long_tree_name) if long_tree_name else None
        long_deep_path = model_dir / str(long_deep_name)
        long_tcn_path = model_dir / str(long_tcn_name) if long_tcn_name else None
        if not (short_ml_path.exists() and short_deep_path.exists() and long_ml_path.exists() and long_deep_path.exists()):
            continue

        try:
            regime_models[str(regime_name)] = {
                "short_ml": MLShortModel.load(str(short_ml_path)),
                "short_tree": TreeShortModel.load(str(short_tree_path)) if short_tree_path is not None and short_tree_path.exists() else None,
                "short_deep": DeepShortModel.load(str(short_deep_path)),
                "short_tcn": DeepTemporalCNNModel.load(str(short_tcn_path)) if short_tcn_path is not None and short_tcn_path.exists() else None,
                "short_calibrator": _load_calibrator(model_dir, files.get("short_calibrator")),
                "short_stacker": (
                    _load_joblib_artifact(model_dir / str(short_stacker_name)) if short_stacker_name else None
                ),
                "long_ml": MLShortModel.load(str(long_ml_path)),
                "long_tree": TreeShortModel.load(str(long_tree_path)) if long_tree_path is not None and long_tree_path.exists() else None,
                "long_deep": DeepShortModel.load(str(long_deep_path)),
                "long_tcn": DeepTemporalCNNModel.load(str(long_tcn_path)) if long_tcn_path is not None and long_tcn_path.exists() else None,
                "long_calibrator": _load_calibrator(model_dir, files.get("long_calibrator")),
                "long_stacker": (
                    _load_joblib_artifact(model_dir / str(long_stacker_name)) if long_stacker_name else None
                ),
                "short_cfg": rcfg.get("short", {}) if isinstance(rcfg.get("short"), dict) else {},
                "long_cfg": rcfg.get("long", {}) if isinstance(rcfg.get("long"), dict) else {},
            }
        except Exception:
            continue

    models["regime_models"] = regime_models
    models["regime_router_enabled"] = bool(regime_models) and bool(regime_router_cfg.get("enabled", False))

    return config, models


def _direction_weights(config: Dict, direction: str) -> Tuple[float, float]:
    d = config.get(direction, {}) if isinstance(config.get(direction), dict) else {}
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
    feature_cols: List[str],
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


def _predict_direction_last(
    *,
    x: np.ndarray,
    seq_x: np.ndarray,
    seq_rows: np.ndarray,
    last_row: int,
    ml_model: MLShortModel,
    tree_model: Optional[TreeShortModel],
    deep_model: DeepShortModel,
    tcn_model: Optional[DeepTemporalCNNModel],
    w_dl: float,
    w_ml: float,
    calibrator,
    stacker_model,
    stacker_feature_cols: List[str],
    mc_samples: int,
) -> Dict[str, float]:
    p_ml_lr_all = ml_model.predict_proba(x)
    if tree_model is not None:
        p_ml_tree_all = tree_model.predict_proba(x)
        p_ml_all = 0.5 * (p_ml_lr_all + p_ml_tree_all)
    else:
        p_ml_tree_all = p_ml_lr_all
        p_ml_all = p_ml_lr_all

    p_dl_lstm_seq = deep_model.predict_proba(seq_x)
    dl_lstm_by_row = {int(r): float(p) for r, p in zip(seq_rows, p_dl_lstm_seq)}
    if tcn_model is not None:
        p_dl_tcn_seq = tcn_model.predict_proba(seq_x)
        dl_tcn_by_row = {int(r): float(p) for r, p in zip(seq_rows, p_dl_tcn_seq)}
    else:
        dl_tcn_by_row = {}
    if last_row not in dl_lstm_by_row:
        raise RuntimeError("No deep prediction for latest row")

    if mc_samples > 0:
        _, p_lstm_mc_std = deep_model.predict_proba_mc(seq_x, n_samples=mc_samples)
        lstm_mc_std_by_row = {int(r): float(s) for r, s in zip(seq_rows, p_lstm_mc_std)}
        if tcn_model is not None:
            _, p_tcn_mc_std = tcn_model.predict_proba_mc(seq_x, n_samples=mc_samples)
            tcn_mc_std_by_row = {int(r): float(s) for r, s in zip(seq_rows, p_tcn_mc_std)}
            mc_std = 0.5 * (
                float(lstm_mc_std_by_row.get(last_row, 0.0)) + float(tcn_mc_std_by_row.get(last_row, 0.0))
            )
        else:
            mc_std = float(lstm_mc_std_by_row.get(last_row, 0.0))
    else:
        mc_std = 0.0

    p_ml_lr = float(p_ml_lr_all[last_row])
    p_ml_tree = float(p_ml_tree_all[last_row])
    p_ml = float(p_ml_all[last_row])
    p_dl_lstm = float(dl_lstm_by_row[last_row])
    p_dl_tcn = float(dl_tcn_by_row.get(last_row, p_dl_lstm))
    p_dl = 0.5 * (p_dl_lstm + p_dl_tcn) if tcn_model is not None else p_dl_lstm
    p_raw = float(w_dl * p_dl + w_ml * p_ml)
    p_base = float(_apply_calibrator(calibrator, np.asarray([p_raw], dtype=float))[0])

    p_final = p_base
    stacker_used = False
    if stacker_model is not None and stacker_feature_cols:
        try:
            x_stacker = _stacker_feature_row(
                p_ml=p_ml,
                p_dl=p_dl,
                p_base=p_base,
                p_ml_lr=p_ml_lr,
                p_ml_tree=p_ml_tree,
                p_dl_lstm=p_dl_lstm,
                p_dl_tcn=p_dl_tcn,
                feature_cols=stacker_feature_cols,
            )
            if np.isfinite(x_stacker).all():
                proba = stacker_model.predict_proba(x_stacker)
                if np.ndim(proba) == 2 and np.shape(proba)[1] >= 2:
                    p_final = float(np.clip(proba[0, 1], 0.0, 1.0))
                    stacker_used = True
        except Exception:
            p_final = p_base
            stacker_used = False

    return {
        "p_ml": p_ml,
        "p_dl": p_dl,
        "p_ml_lr": p_ml_lr,
        "p_ml_tree": p_ml_tree,
        "p_dl_lstm": p_dl_lstm,
        "p_dl_tcn": p_dl_tcn,
        "p_raw": p_raw,
        "p_base": p_base,
        "p_final": p_final,
        "stacker_used": float(1.0 if stacker_used else 0.0),
        "mc_std": mc_std,
    }


def _predict_latest_probabilities(
    feat_df: pd.DataFrame,
    config: Dict,
    models: Dict[str, object],
    mc_samples: int,
    active_regime: Optional[str] = None,
) -> Dict[str, object]:
    feature_cols = config["feature_cols"]
    seq_len = int(config["seq_len"])
    missing = [c for c in feature_cols if c not in feat_df.columns]
    if missing:
        raise ValueError(f"Missing features at prediction time: {missing}")

    work = feat_df[["timestamp", "close", *feature_cols]].copy().dropna().reset_index(drop=True)
    if len(work) < seq_len:
        raise ValueError(f"Not enough rows after feature prep ({len(work)}). Need at least seq_len={seq_len}")

    x = work[feature_cols].to_numpy(dtype=np.float32)
    dummy_y = np.zeros(len(x), dtype=np.float32)
    seq_x, _, seq_rows = build_sequences(x, dummy_y, seq_len=seq_len)
    if len(seq_rows) == 0:
        raise RuntimeError("No valid sequences for deep model prediction")

    last_row = len(work) - 1

    regime_bundle = None
    regime_models = models.get("regime_models", {})
    stacker_feature_cols = models.get("stacker_feature_cols", STACKER_FEATURE_COLS_DEFAULT)
    if not isinstance(stacker_feature_cols, list) or not stacker_feature_cols:
        stacker_feature_cols = list(STACKER_FEATURE_COLS_DEFAULT)
    if isinstance(regime_models, dict) and active_regime:
        regime_bundle = regime_models.get(active_regime)

    if regime_bundle:
        short_ml_model = regime_bundle["short_ml"]
        short_tree_model = regime_bundle.get("short_tree")
        short_deep_model = regime_bundle["short_deep"]
        short_tcn_model = regime_bundle.get("short_tcn")
        short_calibrator = regime_bundle.get("short_calibrator")
        short_stacker_model = regime_bundle.get("short_stacker")
        long_ml_model = regime_bundle["long_ml"]
        long_tree_model = regime_bundle.get("long_tree")
        long_deep_model = regime_bundle["long_deep"]
        long_tcn_model = regime_bundle.get("long_tcn")
        long_calibrator = regime_bundle.get("long_calibrator")
        long_stacker_model = regime_bundle.get("long_stacker")
        short_cfg = regime_bundle.get("short_cfg", {})
        long_cfg = regime_bundle.get("long_cfg", {})
        if isinstance(short_cfg, dict) and "ensemble_dl_weight" in short_cfg and "ensemble_ml_weight" in short_cfg:
            short_w_dl, short_w_ml = float(short_cfg["ensemble_dl_weight"]), float(short_cfg["ensemble_ml_weight"])
        else:
            short_w_dl, short_w_ml = _direction_weights(config, "short")
        if isinstance(long_cfg, dict) and "ensemble_dl_weight" in long_cfg and "ensemble_ml_weight" in long_cfg:
            long_w_dl, long_w_ml = float(long_cfg["ensemble_dl_weight"]), float(long_cfg["ensemble_ml_weight"])
        else:
            long_w_dl, long_w_ml = _direction_weights(config, "long")
        model_regime_used = str(active_regime)
    else:
        short_ml_model = models["short_ml"]
        short_tree_model = models.get("short_tree")
        short_deep_model = models["short_deep"]
        short_tcn_model = models.get("short_tcn")
        short_calibrator = models.get("short_calibrator")
        short_stacker_model = models.get("short_stacker")
        long_ml_model = models.get("long_ml")
        long_tree_model = models.get("long_tree")
        long_deep_model = models.get("long_deep")
        long_tcn_model = models.get("long_tcn")
        long_calibrator = models.get("long_calibrator")
        long_stacker_model = models.get("long_stacker")
        short_w_dl, short_w_ml = _direction_weights(config, "short")
        long_w_dl, long_w_ml = _direction_weights(config, "long")
        model_regime_used = "base"

    s = _predict_direction_last(
        x=x,
        seq_x=seq_x,
        seq_rows=seq_rows,
        last_row=last_row,
        ml_model=short_ml_model,
        tree_model=short_tree_model,
        deep_model=short_deep_model,
        tcn_model=short_tcn_model,
        w_dl=short_w_dl,
        w_ml=short_w_ml,
        calibrator=short_calibrator,
        stacker_model=short_stacker_model,
        stacker_feature_cols=[str(c) for c in stacker_feature_cols],
        mc_samples=mc_samples,
    )

    long_available = bool(regime_bundle) or bool(models.get("long_available"))
    if long_available and long_ml_model is not None and long_deep_model is not None:
        l = _predict_direction_last(
            x=x,
            seq_x=seq_x,
            seq_rows=seq_rows,
            last_row=last_row,
            ml_model=long_ml_model,
            tree_model=long_tree_model,
            deep_model=long_deep_model,
            tcn_model=long_tcn_model,
            w_dl=long_w_dl,
            w_ml=long_w_ml,
            calibrator=long_calibrator,
            stacker_model=long_stacker_model,
            stacker_feature_cols=[str(c) for c in stacker_feature_cols],
            mc_samples=mc_samples,
        )
    else:
        l = {
            "p_ml": float(np.clip(1.0 - s["p_ml"], 0.0, 1.0)),
            "p_dl": float(np.clip(1.0 - s["p_dl"], 0.0, 1.0)),
            "p_ml_lr": float(np.clip(1.0 - s["p_ml_lr"], 0.0, 1.0)),
            "p_ml_tree": float(np.clip(1.0 - s["p_ml_tree"], 0.0, 1.0)),
            "p_dl_lstm": float(np.clip(1.0 - s["p_dl_lstm"], 0.0, 1.0)),
            "p_dl_tcn": float(np.clip(1.0 - s["p_dl_tcn"], 0.0, 1.0)),
            "p_raw": float(np.clip(1.0 - s["p_raw"], 0.0, 1.0)),
            "p_base": float(np.clip(1.0 - s["p_base"], 0.0, 1.0)),
            "p_final": float(np.clip(1.0 - s["p_final"], 0.0, 1.0)),
            "stacker_used": 0.0,
            "mc_std": float(s["mc_std"]),
        }
        long_available = False

    return {
        "timestamp": str(work.loc[last_row, "timestamp"]),
        "close": float(work.loc[last_row, "close"]),
        "p_short": float(np.clip(s["p_final"], 0.0, 1.0)),
        "p_long": float(np.clip(l["p_final"], 0.0, 1.0)),
        "p_short_base": float(np.clip(s["p_base"], 0.0, 1.0)),
        "p_long_base": float(np.clip(l["p_base"], 0.0, 1.0)),
        "p_short_stacker_used": bool(s.get("stacker_used", 0.0) >= 0.5),
        "p_long_stacker_used": bool(l.get("stacker_used", 0.0) >= 0.5),
        "p_short_ml": float(np.clip(s["p_ml"], 0.0, 1.0)),
        "p_short_dl": float(np.clip(s["p_dl"], 0.0, 1.0)),
        "p_short_ml_lr": float(np.clip(s["p_ml_lr"], 0.0, 1.0)),
        "p_short_ml_tree": float(np.clip(s["p_ml_tree"], 0.0, 1.0)),
        "p_short_dl_lstm": float(np.clip(s["p_dl_lstm"], 0.0, 1.0)),
        "p_short_dl_tcn": float(np.clip(s["p_dl_tcn"], 0.0, 1.0)),
        "p_long_ml": float(np.clip(l["p_ml"], 0.0, 1.0)),
        "p_long_dl": float(np.clip(l["p_dl"], 0.0, 1.0)),
        "p_long_ml_lr": float(np.clip(l["p_ml_lr"], 0.0, 1.0)),
        "p_long_ml_tree": float(np.clip(l["p_ml_tree"], 0.0, 1.0)),
        "p_long_dl_lstm": float(np.clip(l["p_dl_lstm"], 0.0, 1.0)),
        "p_long_dl_tcn": float(np.clip(l["p_dl_tcn"], 0.0, 1.0)),
        "p_short_mc_std": float(max(0.0, s["mc_std"])),
        "p_long_mc_std": float(max(0.0, l["mc_std"])),
        "long_available": long_available,
        "model_regime_used": model_regime_used,
        "latest_features": {
            c: float(work.loc[last_row, c]) if np.isfinite(work.loc[last_row, c]) else 0.0
            for c in feature_cols
        },
    }


def _estimate_expected_forward_return(
    prob: float,
    calibration_csv: Optional[Path],
    prob_columns: Tuple[str, ...],
    ret_col: str,
) -> float:
    if calibration_csv is None or not calibration_csv.exists():
        return 0.0

    df = pd.read_csv(calibration_csv)
    if ret_col not in df.columns:
        if "fwd_ret" in df.columns:
            ret_col = "fwd_ret"
        else:
            return 0.0

    prob_series = None
    for col in prob_columns:
        if col in df.columns:
            prob_series = pd.to_numeric(df[col], errors="coerce")
            break

    if prob_series is None and "p_ensemble" in df.columns:
        base = pd.to_numeric(df["p_ensemble"], errors="coerce")
        if "long" in " ".join(prob_columns):
            prob_series = 1.0 - base
        else:
            prob_series = base

    if prob_series is None:
        return 0.0

    x = prob_series.to_numpy(dtype=float)
    y = pd.to_numeric(df[ret_col], errors="coerce").to_numpy(dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 30:
        return float(np.nanmean(y)) if len(y) else 0.0

    bandwidth = 0.07
    w = np.exp(-np.abs(x - prob) / bandwidth)
    if float(np.sum(w)) <= 1e-12:
        return float(np.mean(y))

    exp_ret = float(np.sum(w * y) / np.sum(w))
    return float(np.clip(exp_ret, -0.2, 0.2))


def _detect_regime_heuristic(candles: pd.DataFrame, vol_window: int, trend_window: int) -> Tuple[str, float]:
    if len(candles) < max(vol_window + 5, trend_window + 5):
        return "range", 1.0

    close = pd.to_numeric(candles["close"], errors="coerce")
    ret = close.pct_change()

    vol_series = ret.rolling(vol_window).std()
    vol_recent = float(vol_series.iloc[-1]) if np.isfinite(vol_series.iloc[-1]) else 0.0
    vol_threshold = float(vol_series.quantile(0.75)) if np.isfinite(vol_series.quantile(0.75)) else 0.0

    ema_fast = close.ewm(span=max(6, trend_window // 4), adjust=False).mean()
    ema_slow = close.ewm(span=max(12, trend_window), adjust=False).mean()
    trend_strength = float((ema_fast.iloc[-1] / ema_slow.iloc[-1]) - 1.0) if ema_slow.iloc[-1] != 0 else 0.0

    if vol_recent > vol_threshold and vol_recent > 0:
        return "high_vol", 0.6
    if trend_strength > 0.004:
        return "trend_up", 1.1
    if trend_strength < -0.004:
        return "trend_down", 1.1
    return "range", 0.9


def _detect_regime(
    candles: pd.DataFrame,
    *,
    vol_window: int,
    trend_window: int,
    regime_model=None,
    feature_row: Optional[Dict[str, float]] = None,
    feature_cols: Optional[List[str]] = None,
) -> Tuple[str, float, str, float]:
    heuristic_regime, heuristic_mult = _detect_regime_heuristic(candles, vol_window, trend_window)

    if regime_model is None or feature_row is None or not feature_cols:
        return heuristic_regime, heuristic_mult, "heuristic", 0.0

    try:
        pred_regime, pred_conf = predict_regime(
            model=regime_model,
            feature_row=feature_row,
            feature_cols=feature_cols,
        )
    except Exception:
        return heuristic_regime, heuristic_mult, "heuristic", 0.0

    if pred_regime in {"trend_up", "trend_down", "high_vol", "range"} and pred_conf >= 0.40:
        return pred_regime, heuristic_mult, "learned", float(pred_conf)
    return heuristic_regime, heuristic_mult, "heuristic", float(pred_conf)


def _adjust_thresholds_by_regime(short_thr: float, long_thr: float, regime: str) -> Tuple[float, float, float]:
    risk_mult = 1.0
    if regime == "trend_up":
        short_thr = min(0.95, short_thr + 0.03)
        long_thr = max(0.05, long_thr - 0.03)
        risk_mult = 1.1
    elif regime == "trend_down":
        short_thr = max(0.05, short_thr - 0.03)
        long_thr = min(0.95, long_thr + 0.03)
        risk_mult = 1.1
    elif regime == "high_vol":
        short_thr = min(0.95, short_thr + 0.02)
        long_thr = min(0.95, long_thr + 0.02)
        risk_mult = 0.6
    else:
        risk_mult = 0.9
    return short_thr, long_thr, risk_mult


def _safe_optional_float(value) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except Exception:
        return None
    if not np.isfinite(out):
        return None
    return out


def _resolve_conformal_config(config: Dict, selected_regime_cfg: Dict) -> Tuple[bool, float, float, float]:
    base_cfg = config.get("conformal", {}) if isinstance(config.get("conformal"), dict) else {}
    enabled = bool(base_cfg.get("enabled", False))
    alpha = _safe_optional_float(base_cfg.get("alpha"))
    if alpha is None:
        alpha = 0.10
    short_q = _safe_optional_float(base_cfg.get("short_quantile"))
    long_q = _safe_optional_float(base_cfg.get("long_quantile"))

    if isinstance(selected_regime_cfg, dict):
        regime_conformal = selected_regime_cfg.get("conformal", {})
        if isinstance(regime_conformal, dict):
            rq_short = _safe_optional_float(regime_conformal.get("short_quantile"))
            rq_long = _safe_optional_float(regime_conformal.get("long_quantile"))
            if rq_short is not None:
                short_q = rq_short
            if rq_long is not None:
                long_q = rq_long

    if short_q is None:
        short_q = 0.0
    if long_q is None:
        long_q = 0.0
    enabled = bool(enabled and (short_q > 0.0 or long_q > 0.0))
    return enabled, float(alpha), float(short_q), float(long_q)


def _threshold_confidence(prob: float, threshold: float) -> float:
    if prob < threshold:
        return 0.0
    denom = max(1e-8, 1.0 - threshold)
    return float(np.clip((prob - threshold) / denom, 0.0, 1.0))


def _edge_confidence(edge: float, min_net_edge: float, edge_scale_at: float) -> float:
    if edge <= min_net_edge:
        return 0.0
    denom = max(1e-8, edge_scale_at - min_net_edge)
    return float(np.clip((edge - min_net_edge) / denom, 0.0, 1.0))


def _choose_action_fee_aware(
    p_short: float,
    p_long: float,
    short_threshold: float,
    long_threshold: float,
    exp_net_short: float,
    exp_net_long: float,
    min_net_edge: float,
    edge_scale_at: float,
) -> Tuple[str, float, float, str]:
    short_threshold_conf = _threshold_confidence(p_short, short_threshold)
    long_threshold_conf = _threshold_confidence(p_long, long_threshold)

    short_edge_conf = _edge_confidence(exp_net_short, min_net_edge, edge_scale_at)
    long_edge_conf = _edge_confidence(exp_net_long, min_net_edge, edge_scale_at)

    short_conf = 0.5 * short_threshold_conf + 0.5 * short_edge_conf
    long_conf = 0.5 * long_threshold_conf + 0.5 * long_edge_conf

    short_valid = short_threshold_conf > 0 and exp_net_short >= min_net_edge
    long_valid = long_threshold_conf > 0 and exp_net_long >= min_net_edge

    if short_valid and long_valid:
        if exp_net_short >= exp_net_long:
            return "short", float(np.clip(short_conf, 0.0, 1.0)), exp_net_short, "short edge stronger"
        return "long", float(np.clip(long_conf, 0.0, 1.0)), exp_net_long, "long edge stronger"

    if short_valid:
        return "short", float(np.clip(short_conf, 0.0, 1.0)), exp_net_short, "short passed threshold and net edge"

    if long_valid:
        return "long", float(np.clip(long_conf, 0.0, 1.0)), exp_net_long, "long passed threshold and net edge"

    if short_threshold_conf > 0 and exp_net_short < min_net_edge:
        return "hold", 0.0, 0.0, "short signal exists but expected net edge is below costs"

    if long_threshold_conf > 0 and exp_net_long < min_net_edge:
        return "hold", 0.0, 0.0, "long signal exists but expected net edge is below costs"

    return "hold", 0.0, 0.0, "inside hold zone (no strong long/short signal)"


def _uncertainty(
    *,
    p_short: float,
    p_long: float,
    p_short_ml: float,
    p_short_dl: float,
    p_long_ml: float,
    p_long_dl: float,
    p_short_mc_std: float,
    p_long_mc_std: float,
) -> Tuple[float, float, float, float]:
    short_disagreement = float(abs(p_short_ml - p_short_dl))
    long_disagreement = float(abs(p_long_ml - p_long_dl))
    model_disagreement = 0.5 * (short_disagreement + long_disagreement)

    mc_component = float(min(1.0, (0.5 * (p_short_mc_std + p_long_mc_std)) / 0.08))
    directional_conflict = float(np.clip(p_short + p_long - 1.0, 0.0, 1.0))

    score = float(np.clip(0.4 * model_disagreement + 0.4 * mc_component + 0.2 * directional_conflict, 0.0, 1.0))
    prob_gap = float(abs(p_long - p_short))
    return short_disagreement, long_disagreement, score, prob_gap


def _meta_feature_row(
    *,
    action: str,
    p_short: float,
    p_long: float,
    short_threshold: float,
    long_threshold: float,
    short_disagreement: float,
    long_disagreement: float,
) -> Dict[str, float]:
    short_edge = float(p_short - short_threshold)
    long_edge = float(p_long - long_threshold)
    edge_selected = short_edge if action == "short" else long_edge
    return {
        "p_short": float(p_short),
        "p_long": float(p_long),
        "short_edge": short_edge,
        "long_edge": long_edge,
        "edge_selected": float(edge_selected),
        "prob_gap": float(abs(p_long - p_short)),
        "short_disagreement": float(short_disagreement),
        "long_disagreement": float(long_disagreement),
        "directional_conflict": float(max(0.0, p_short + p_long - 1.0)),
        "action_is_short": 1.0 if action == "short" else 0.0,
    }


def _predict_meta_probability(meta_model, feature_row: Dict[str, float], feature_cols: List[str]) -> float:
    if meta_model is None:
        return 0.0
    x = np.asarray([[float(feature_row.get(c, 0.0)) for c in feature_cols]], dtype=float)
    proba = meta_model.predict_proba(x)
    if proba.ndim != 2 or proba.shape[1] < 2:
        return 0.0
    return float(np.clip(proba[0, 1], 0.0, 1.0))


def _compute_drift_score(latest_features: Dict[str, float], drift_reference: Dict[str, Dict[str, float]]) -> float:
    if not drift_reference:
        return 0.0

    z_values: List[float] = []
    for feat, stats in drift_reference.items():
        if feat not in latest_features:
            continue
        mean = float(stats.get("mean", np.nan))
        std = float(stats.get("std", np.nan))
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 1e-12:
            continue
        value = float(latest_features.get(feat, np.nan))
        if not np.isfinite(value):
            continue
        z = abs((value - mean) / std)
        z_values.append(float(min(6.0, z)))

    if not z_values:
        return 0.0
    return float(np.clip(np.mean(z_values) / 6.0, 0.0, 1.0))


def _load_microstructure_snapshot(
    market: Optional[str],
    *,
    orderbook_depth: int,
    trades_limit: int,
) -> Dict[str, float]:
    default = {
        "available": False,
        "orderbook_spread_rate": np.nan,
        "orderbook_imbalance": 0.0,
        "orderbook_top_imbalance": 0.0,
        "orderbook_weighted_pressure": 0.0,
        "flow_imbalance": 0.0,
        "flow_price_trend": 0.0,
    }
    if not market:
        return default

    client = BitvavoClient()

    book_features = {
        "available": False,
        "spread_rate": np.nan,
        "imbalance": 0.0,
        "top_size_imbalance": 0.0,
        "weighted_pressure": 0.0,
    }
    flow_features = {
        "available": False,
        "flow_imbalance": 0.0,
        "price_trend": 0.0,
    }

    try:
        book_payload = client.get_order_book(market=market, depth=max(5, int(orderbook_depth)))
        book_features = compute_order_book_features(book_payload)
    except Exception:
        pass

    try:
        trades_df = client.get_trades(market=market, limit=max(20, int(trades_limit)))
        flow_features = compute_trade_flow_features(trades_df)
    except Exception:
        pass

    available = bool(book_features.get("available") or flow_features.get("available"))
    return {
        "available": available,
        "orderbook_spread_rate": float(book_features.get("spread_rate", np.nan)),
        "orderbook_imbalance": float(book_features.get("imbalance", 0.0)),
        "orderbook_top_imbalance": float(book_features.get("top_size_imbalance", 0.0)),
        "orderbook_weighted_pressure": float(book_features.get("weighted_pressure", 0.0)),
        "flow_imbalance": float(flow_features.get("flow_imbalance", 0.0)),
        "flow_price_trend": float(flow_features.get("price_trend", 0.0)),
    }


def build_advice(args: argparse.Namespace) -> AdviceResult:
    account_balance = float(getattr(args, "account_balance", 10000.0))
    risk_per_trade = float(getattr(args, "risk_per_trade", 0.01))
    stop_loss = float(getattr(args, "stop_loss", 0.01))
    leverage = float(getattr(args, "leverage", 1.0))
    max_margin_fraction = float(getattr(args, "max_margin_fraction", 0.30))
    fee_rate = float(getattr(args, "fee_rate", 0.001))
    slippage_rate = float(getattr(args, "slippage_rate", 0.0003))
    borrow_rate_per_bar = float(getattr(args, "borrow_rate_per_bar", 0.0))
    min_net_edge = float(getattr(args, "min_net_edge", 0.0005))
    edge_scale_at = float(getattr(args, "edge_scale_at", 0.01))
    max_uncertainty = float(getattr(args, "max_uncertainty", 0.45))
    min_direction_separation = float(getattr(args, "min_direction_separation", 0.05))
    mc_samples = int(getattr(args, "mc_samples", 20))
    dynamic_sizing = bool(getattr(args, "dynamic_sizing", True))
    min_size_fraction = float(getattr(args, "min_size_fraction", 0.10))

    if account_balance <= 0:
        raise ValueError("--account-balance must be > 0")
    if not (0 < risk_per_trade <= 0.1):
        raise ValueError("--risk-per-trade should be in (0, 0.1]")
    if not (0 < stop_loss <= 0.1):
        raise ValueError("--stop-loss should be in (0, 0.1]")
    if leverage <= 0:
        raise ValueError("--leverage must be > 0")
    if not (0 < max_margin_fraction <= 1):
        raise ValueError("--max-margin-fraction must be in (0, 1]")

    model_dir = Path(args.model_dir)
    config, models = _load_models(model_dir)

    candles, feat_df, _ = _load_feature_source(args, config)
    base_latest = _predict_latest_probabilities(
        feat_df,
        config,
        models,
        mc_samples=mc_samples,
        active_regime=None,
    )
    regime, regime_risk_multiplier, regime_source, regime_confidence = _detect_regime(
        candles,
        regime_model=models.get("regime_classifier"),
        feature_row=base_latest.get("latest_features", {}),
        feature_cols=config.get("feature_cols", []),
        vol_window=int(getattr(args, "regime_vol_window", 48)),
        trend_window=int(getattr(args, "regime_trend_window", 96)),
    )
    active_regime = regime if bool(models.get("regime_router_enabled", False)) else None
    latest = (
        _predict_latest_probabilities(
            feat_df,
            config,
            models,
            mc_samples=mc_samples,
            active_regime=active_regime,
        )
        if active_regime
        else base_latest
    )

    regime_router_cfg = config.get("regime_router", {}) if isinstance(config.get("regime_router"), dict) else {}
    regimes_cfg = regime_router_cfg.get("regimes", {}) if isinstance(regime_router_cfg.get("regimes"), dict) else {}
    selected_regime_cfg = {}
    if latest.get("model_regime_used") and latest.get("model_regime_used") != "base":
        selected_regime_cfg = regimes_cfg.get(str(latest.get("model_regime_used")), {})
    if not isinstance(selected_regime_cfg, dict):
        selected_regime_cfg = {}

    short_threshold = (
        float(args.short_threshold)
        if args.short_threshold is not None
        else float(
            selected_regime_cfg.get("short", {}).get(
                "enter_threshold",
                config.get("short", {}).get("enter_threshold", config.get("enter_threshold", 0.6)),
            )
        )
    )
    long_threshold = (
        float(args.long_threshold)
        if args.long_threshold is not None
        else float(
            selected_regime_cfg.get("long", {}).get(
                "enter_threshold",
                config.get("long", {}).get("enter_threshold", max(0.05, min(0.95, 1.0 - short_threshold))),
            )
        )
    )

    short_threshold, long_threshold, regime_threshold_risk = _adjust_thresholds_by_regime(
        short_threshold,
        long_threshold,
        regime,
    )
    regime_risk_multiplier *= regime_threshold_risk

    horizon_bars = int(config.get("horizon_bars", 12))
    expected_hold_bars = int(args.expected_hold_bars) if args.expected_hold_bars else horizon_bars

    if args.calibration_csv:
        calib_path = Path(args.calibration_csv)
    else:
        calib_path = model_dir / "test_predictions.csv"

    p_short = float(latest["p_short"])
    p_long = float(latest["p_long"])
    conformal_enabled, conformal_alpha, conformal_q_short, conformal_q_long = _resolve_conformal_config(
        config=config,
        selected_regime_cfg=selected_regime_cfg,
    )
    if bool(getattr(args, "disable_conformal_gate", False)):
        conformal_enabled = False

    conformal_short_lower = float(np.clip(p_short - conformal_q_short, 0.0, 1.0))
    conformal_short_upper = float(np.clip(p_short + conformal_q_short, 0.0, 1.0))
    conformal_long_lower = float(np.clip(p_long - conformal_q_long, 0.0, 1.0))
    conformal_long_upper = float(np.clip(p_long + conformal_q_long, 0.0, 1.0))

    micro = _load_microstructure_snapshot(
        args.market,
        orderbook_depth=int(getattr(args, "orderbook_depth", 25)),
        trades_limit=int(getattr(args, "trades_limit", 120)),
    )

    event_snapshot = {
        "event_feed_available": False,
        "event_risk_score": 0.0,
        "event_blocked": False,
        "event_source": "none",
        "news_source": "none",
        "next_event_name": "",
        "minutes_to_next_event": np.nan,
        "next_event_importance": 0,
        "macro_risk_score": 0.0,
        "news_risk_score": 0.0,
        "top_news_title": "",
        "news_count_recent": 0,
    }
    if not bool(getattr(args, "disable_event_filter", False)):
        try:
            event_snapshot = build_event_risk_snapshot(
                event_provider=str(getattr(args, "event_provider", "tradingeconomics")),
                event_api_key=str(getattr(args, "event_api_key", "guest:guest")),
                event_countries_raw=str(getattr(args, "event_countries", "United States,Euro Area")),
                event_importance_threshold=int(getattr(args, "event_importance_threshold", 2)),
                event_block_before_minutes=int(getattr(args, "event_block_before_minutes", 90)),
                event_block_after_minutes=int(getattr(args, "event_block_after_minutes", 60)),
                event_block_threshold=float(getattr(args, "event_block_threshold", 0.85)),
                news_provider=str(getattr(args, "news_provider", "cryptocompare")),
                news_lookback_minutes=int(getattr(args, "news_lookback_minutes", 120)),
                news_block_threshold=float(getattr(args, "news_block_threshold", 0.85)),
                news_keywords_raw=str(getattr(args, "news_keywords", "") or ""),
                timeout_sec=int(getattr(args, "event_timeout_sec", 8)),
            )
        except Exception:
            event_snapshot = dict(event_snapshot)

    multipliers = [int(v) for v in config.get("multi_horizon_multipliers", [1])]
    multipliers = sorted(set([m for m in multipliers if m > 0])) or [1]

    short_return_feature = build_return_feature_row(
        p_short=p_short,
        p_long=p_long,
        p_ml_short=float(latest["p_short_ml"]),
        p_dl_short=float(latest["p_short_dl"]),
        p_ml_long=float(latest["p_long_ml"]),
        p_dl_long=float(latest["p_long_dl"]),
        short_threshold=float(short_threshold),
        long_threshold=float(long_threshold),
        action="short",
    )
    long_return_feature = build_return_feature_row(
        p_short=p_short,
        p_long=p_long,
        p_ml_short=float(latest["p_short_ml"]),
        p_dl_short=float(latest["p_short_dl"]),
        p_ml_long=float(latest["p_long_ml"]),
        p_dl_long=float(latest["p_long_dl"]),
        short_threshold=float(short_threshold),
        long_threshold=float(long_threshold),
        action="long",
    )
    short_return_dist = {"mean": 0.0, "q10": 0.0, "q50": 0.0, "q90": 0.0}
    long_return_dist = {"mean": 0.0, "q10": 0.0, "q50": 0.0, "q90": 0.0}
    if models.get("return_model_short") is not None:
        try:
            short_return_dist = predict_return_distribution(models["return_model_short"], short_return_feature)
        except Exception:
            short_return_dist = {"mean": 0.0, "q10": 0.0, "q50": 0.0, "q90": 0.0}
    if models.get("return_model_long") is not None:
        try:
            long_return_dist = predict_return_distribution(models["return_model_long"], long_return_feature)
        except Exception:
            long_return_dist = {"mean": 0.0, "q10": 0.0, "q50": 0.0, "q90": 0.0}

    exp_fwd_short: Dict[int, float] = {}
    exp_fwd_long: Dict[int, float] = {}
    for m in multipliers:
        ret_col = f"fwd_ret_h{m}"
        exp_fwd_short[m] = _estimate_expected_forward_return(
            p_short,
            calib_path,
            prob_columns=("p_short", "p_ensemble_short", "p_ensemble"),
            ret_col=ret_col,
        )
        exp_fwd_long[m] = _estimate_expected_forward_return(
            p_long,
            calib_path,
            prob_columns=("p_long", "p_ensemble_long", "long_probability"),
            ret_col=ret_col,
        )

    round_trip_cost = 2.0 * (fee_rate + slippage_rate)
    short_borrow_cost = borrow_rate_per_bar * expected_hold_bars

    if models.get("return_model_short") is not None:
        exp_gross_short = float(short_return_dist.get("mean", 0.0))
        exp_gross_short_q10 = float(short_return_dist.get("q10", exp_gross_short))
        exp_gross_short_q50 = float(short_return_dist.get("q50", exp_gross_short))
        exp_gross_short_q90 = float(short_return_dist.get("q90", exp_gross_short))
    else:
        exp_gross_short = -exp_fwd_short.get(1, 0.0)
        exp_gross_short_q10 = exp_gross_short
        exp_gross_short_q50 = exp_gross_short
        exp_gross_short_q90 = exp_gross_short

    if models.get("return_model_long") is not None:
        exp_gross_long = float(long_return_dist.get("mean", 0.0))
        exp_gross_long_q10 = float(long_return_dist.get("q10", exp_gross_long))
        exp_gross_long_q50 = float(long_return_dist.get("q50", exp_gross_long))
        exp_gross_long_q90 = float(long_return_dist.get("q90", exp_gross_long))
    else:
        exp_gross_long = exp_fwd_long.get(1, 0.0)
        exp_gross_long_q10 = exp_gross_long
        exp_gross_long_q50 = exp_gross_long
        exp_gross_long_q90 = exp_gross_long

    exp_net_short = exp_gross_short - round_trip_cost - short_borrow_cost
    exp_net_long = exp_gross_long - round_trip_cost

    # In high volatility we require a slightly stronger edge.
    effective_min_edge = min_net_edge * (1.3 if regime == "high_vol" else 1.0)

    action, confidence, exp_net_selected, reason = _choose_action_fee_aware(
        p_short=p_short,
        p_long=p_long,
        short_threshold=short_threshold,
        long_threshold=long_threshold,
        exp_net_short=exp_net_short,
        exp_net_long=exp_net_long,
        min_net_edge=effective_min_edge,
        edge_scale_at=edge_scale_at,
    )

    conformal_blocked = False
    if action == "short" and conformal_enabled and conformal_short_lower < short_threshold:
        action = "hold"
        confidence = 0.0
        exp_net_selected = 0.0
        conformal_blocked = True
        reason = "trade blocked by conformal uncertainty gate (short lower bound below threshold)"
    elif action == "long" and conformal_enabled and conformal_long_lower < long_threshold:
        action = "hold"
        confidence = 0.0
        exp_net_selected = 0.0
        conformal_blocked = True
        reason = "trade blocked by conformal uncertainty gate (long lower bound below threshold)"

    exp_net_short_q10 = exp_gross_short_q10 - round_trip_cost - short_borrow_cost
    exp_net_long_q10 = exp_gross_long_q10 - round_trip_cost
    tail_risk_blocked = False
    if action == "short" and exp_net_short_q10 < -effective_min_edge:
        action = "hold"
        confidence = 0.0
        exp_net_selected = 0.0
        tail_risk_blocked = True
        reason = "trade blocked by short tail-risk filter (q10 too negative)"
    elif action == "long" and exp_net_long_q10 < -effective_min_edge:
        action = "hold"
        confidence = 0.0
        exp_net_selected = 0.0
        tail_risk_blocked = True
        reason = "trade blocked by long tail-risk filter (q10 too negative)"

    short_disagreement, long_disagreement, uncertainty_score, prob_gap = _uncertainty(
        p_short=p_short,
        p_long=p_long,
        p_short_ml=float(latest["p_short_ml"]),
        p_short_dl=float(latest["p_short_dl"]),
        p_long_ml=float(latest["p_long_ml"]),
        p_long_dl=float(latest["p_long_dl"]),
        p_short_mc_std=float(latest["p_short_mc_std"]),
        p_long_mc_std=float(latest["p_long_mc_std"]),
    )

    uncertainty_blocked = False
    if action != "hold":
        if uncertainty_score > max_uncertainty:
            action = "hold"
            confidence = 0.0
            exp_net_selected = 0.0
            uncertainty_blocked = True
            reason = "trade blocked by uncertainty score"
        elif prob_gap < min_direction_separation:
            action = "hold"
            confidence = 0.0
            exp_net_selected = 0.0
            uncertainty_blocked = True
            reason = "trade blocked by weak directional separation"

    horizon_blocked = False
    horizon_alignment_score = 1.0
    if action != "hold" and bool(getattr(args, "require_horizon_agreement", True)):
        if action == "long":
            horizon_nets = [exp_fwd_long[m] - round_trip_cost for m in multipliers]
        else:
            horizon_nets = [(-exp_fwd_short[m]) - round_trip_cost - short_borrow_cost for m in multipliers]

        positive = sum(1 for r in horizon_nets if r >= effective_min_edge * 0.5)
        horizon_alignment_score = float(positive / max(1, len(horizon_nets)))
        if horizon_alignment_score < float(getattr(args, "min_horizon_consensus", 0.67)):
            action = "hold"
            confidence = 0.0
            exp_net_selected = 0.0
            horizon_blocked = True
            reason = "trade blocked by weak multi-horizon agreement"

    microstructure_blocked = False
    if action != "hold" and not bool(getattr(args, "disable_microstructure_filter", False)):
        ob_th = float(getattr(args, "orderbook_imbalance_threshold", 0.12))
        flow_th = float(getattr(args, "flow_imbalance_threshold", 0.08))
        spread_rate = float(micro.get("orderbook_spread_rate", np.nan))
        ob_imb = float(micro.get("orderbook_imbalance", 0.0))
        flow_imb = float(micro.get("flow_imbalance", 0.0))
        if np.isfinite(spread_rate) and spread_rate > 0.0015:
            action = "hold"
            confidence = 0.0
            exp_net_selected = 0.0
            microstructure_blocked = True
            reason = "trade blocked by wide spread microstructure"
        elif action == "long" and ob_imb <= -abs(ob_th) and flow_imb <= -abs(flow_th):
            action = "hold"
            confidence = 0.0
            exp_net_selected = 0.0
            microstructure_blocked = True
            reason = "trade blocked by bearish orderbook/flow imbalance"
        elif action == "short" and ob_imb >= abs(ob_th) and flow_imb >= abs(flow_th):
            action = "hold"
            confidence = 0.0
            exp_net_selected = 0.0
            microstructure_blocked = True
            reason = "trade blocked by bullish orderbook/flow imbalance"

    event_blocked = False
    if action != "hold" and bool(event_snapshot.get("event_blocked", False)):
        if not bool(getattr(args, "allow_trade_under_event_risk", False)):
            action = "hold"
            confidence = 0.0
            exp_net_selected = 0.0
            event_blocked = True
            reason = "trade blocked by event/news risk filter"

    meta_cfg = config.get("meta_filter", {}) if isinstance(config.get("meta_filter"), dict) else {}
    meta_feature_cols = meta_cfg.get("feature_cols", [])
    if not isinstance(meta_feature_cols, list) or not meta_feature_cols:
        meta_feature_cols = [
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
    meta_threshold = (
        float(args.meta_min_confidence)
        if args.meta_min_confidence is not None
        else float(meta_cfg.get("min_confidence", 0.55))
    )
    meta_filter_enabled = bool(meta_cfg.get("enabled", False)) and (models.get("meta_filter") is not None)
    if getattr(args, "disable_meta_filter", False):
        meta_filter_enabled = False

    meta_trade_probability = 0.0
    meta_trade_allowed = True
    if action in {"short", "long"} and meta_filter_enabled:
        meta_row = _meta_feature_row(
            action=action,
            p_short=p_short,
            p_long=p_long,
            short_threshold=short_threshold,
            long_threshold=long_threshold,
            short_disagreement=short_disagreement,
            long_disagreement=long_disagreement,
        )
        meta_trade_probability = _predict_meta_probability(models.get("meta_filter"), meta_row, meta_feature_cols)
        meta_trade_allowed = bool(meta_trade_probability >= meta_threshold)
        if not meta_trade_allowed:
            action = "hold"
            confidence = 0.0
            exp_net_selected = 0.0
            reason = "trade blocked by meta-filter (low expected profitability)"

    drift_cfg = config.get("drift", {}) if isinstance(config.get("drift"), dict) else {}
    drift_reference = drift_cfg.get("feature_reference", {})
    drift_threshold = (
        float(args.drift_threshold)
        if args.drift_threshold is not None
        else float(drift_cfg.get("threshold_default", 0.55))
    )
    drift_score = _compute_drift_score(
        latest_features=latest.get("latest_features", {}),
        drift_reference=drift_reference if isinstance(drift_reference, dict) else {},
    )
    drift_flag = bool(drift_score >= drift_threshold)
    if drift_flag and action != "hold" and not bool(getattr(args, "allow_trade_under_drift", False)):
        action = "hold"
        confidence = 0.0
        exp_net_selected = 0.0
        reason = "trade blocked by drift detector"

    risk_budget = float(account_balance * risk_per_trade)
    max_margin_by_risk = risk_budget / (stop_loss * leverage)
    max_margin_by_cap = account_balance * max_margin_fraction
    margin_cap = min(max_margin_by_risk, max_margin_by_cap)

    if dynamic_sizing and action != "hold":
        edge_factor = _edge_confidence(exp_net_selected, effective_min_edge, edge_scale_at)
        uncertainty_factor = max(0.0, 1.0 - uncertainty_score)
        size_factor = confidence * edge_factor * uncertainty_factor * regime_risk_multiplier
        if size_factor > 0:
            size_factor = float(np.clip(size_factor, min_size_fraction, 1.0))
    else:
        size_factor = confidence if action != "hold" else 0.0

    recommended_margin = margin_cap * size_factor if action != "hold" else 0.0
    recommended_notional = recommended_margin * leverage
    max_loss_if_stop = recommended_notional * stop_loss

    order_action = "hold"
    if action == "long":
        order_action = "buy"
    elif action == "short":
        order_action = "sell"

    if action == "long":
        estimated_horizon_return = exp_gross_long
    elif action == "short":
        estimated_horizon_return = -exp_gross_short
    else:
        estimated_horizon_return = 0.5 * (exp_gross_long - exp_gross_short)

    exp_price = float(latest["close"]) * (1.0 + estimated_horizon_return)
    orderbook_spread_rate = float(micro.get("orderbook_spread_rate", np.nan))
    if not np.isfinite(orderbook_spread_rate):
        orderbook_spread_rate = 0.0

    return AdviceResult(
        timestamp=str(latest["timestamp"]),
        market_price=float(latest["close"]),
        horizon_bars=horizon_bars,
        short_probability=p_short,
        long_probability=p_long,
        long_proxy_probability=float(p_long),
        short_threshold=float(short_threshold),
        long_threshold=float(long_threshold),
        regime=regime,
        regime_source=str(regime_source),
        regime_confidence=float(regime_confidence),
        model_regime_used=str(latest.get("model_regime_used", "base")),
        regime_risk_multiplier=float(regime_risk_multiplier),
        action=action,
        order_action=order_action,
        decision_reason=reason,
        confidence=float(confidence),
        account_balance_eur=account_balance,
        risk_budget_eur=float(risk_budget),
        leverage=leverage,
        stop_loss=stop_loss,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        borrow_rate_per_bar=borrow_rate_per_bar,
        expected_hold_bars=int(expected_hold_bars),
        round_trip_cost_rate=float(round_trip_cost),
        short_borrow_cost_rate=float(short_borrow_cost),
        min_net_edge=float(effective_min_edge),
        expected_gross_return_short=float(exp_gross_short),
        expected_gross_return_short_q10=float(exp_gross_short_q10),
        expected_gross_return_short_q50=float(exp_gross_short_q50),
        expected_gross_return_short_q90=float(exp_gross_short_q90),
        expected_net_return_short=float(exp_net_short),
        expected_gross_return_long=float(exp_gross_long),
        expected_gross_return_long_q10=float(exp_gross_long_q10),
        expected_gross_return_long_q50=float(exp_gross_long_q50),
        expected_gross_return_long_q90=float(exp_gross_long_q90),
        expected_net_return_long=float(exp_net_long),
        expected_net_return_selected=float(exp_net_selected),
        expected_net_return_short_h1=float(exp_net_short),
        expected_net_return_long_h1=float(exp_net_long),
        horizon_alignment_score=float(horizon_alignment_score),
        horizon_blocked=bool(horizon_blocked),
        short_model_disagreement=float(short_disagreement),
        long_model_disagreement=float(long_disagreement),
        short_mc_std=float(latest["p_short_mc_std"]),
        long_mc_std=float(latest["p_long_mc_std"]),
        probability_gap=float(prob_gap),
        uncertainty_score=float(uncertainty_score),
        uncertainty_blocked=bool(uncertainty_blocked),
        conformal_enabled=bool(conformal_enabled),
        conformal_blocked=bool(conformal_blocked),
        conformal_alpha=float(conformal_alpha),
        conformal_quantile_short=float(conformal_q_short),
        conformal_quantile_long=float(conformal_q_long),
        conformal_short_lower=float(conformal_short_lower),
        conformal_short_upper=float(conformal_short_upper),
        conformal_long_lower=float(conformal_long_lower),
        conformal_long_upper=float(conformal_long_upper),
        tail_risk_blocked=bool(tail_risk_blocked),
        max_uncertainty=max_uncertainty,
        min_direction_separation=min_direction_separation,
        meta_filter_enabled=bool(meta_filter_enabled),
        meta_trade_probability=float(meta_trade_probability),
        meta_trade_threshold=float(meta_threshold),
        meta_trade_allowed=bool(meta_trade_allowed),
        drift_score=float(drift_score),
        drift_flag=bool(drift_flag),
        drift_threshold=float(drift_threshold),
        microstructure_available=bool(micro.get("available", False)),
        orderbook_spread_rate=float(orderbook_spread_rate),
        orderbook_imbalance=float(micro.get("orderbook_imbalance", 0.0)),
        orderbook_top_imbalance=float(micro.get("orderbook_top_imbalance", 0.0)),
        orderbook_weighted_pressure=float(micro.get("orderbook_weighted_pressure", 0.0)),
        flow_imbalance=float(micro.get("flow_imbalance", 0.0)),
        flow_price_trend=float(micro.get("flow_price_trend", 0.0)),
        microstructure_blocked=bool(microstructure_blocked),
        event_feed_available=bool(event_snapshot.get("event_feed_available", False)),
        event_risk_score=float(event_snapshot.get("event_risk_score", 0.0)),
        event_blocked=bool(event_blocked),
        event_source=str(event_snapshot.get("event_source", "none")),
        news_source=str(event_snapshot.get("news_source", "none")),
        next_event_name=str(event_snapshot.get("next_event_name", "")),
        minutes_to_next_event=float(event_snapshot.get("minutes_to_next_event", np.nan)),
        next_event_importance=int(event_snapshot.get("next_event_importance", 0)),
        macro_risk_score=float(event_snapshot.get("macro_risk_score", 0.0)),
        news_risk_score=float(event_snapshot.get("news_risk_score", 0.0)),
        top_news_title=str(event_snapshot.get("top_news_title", "")),
        news_count_recent=int(event_snapshot.get("news_count_recent", 0)),
        long_model_available=bool(latest["long_available"]),
        recommended_margin_eur=float(recommended_margin),
        recommended_notional_eur=float(recommended_notional),
        max_loss_if_stop_eur=float(max_loss_if_stop),
        estimated_horizon_return=float(estimated_horizon_return),
        estimated_horizon_price=float(exp_price),
    )


def main() -> None:
    args = _parse_args()
    advice = build_advice(args)

    payload = asdict(advice)
    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved advice JSON: {out_path}")

    if args.json:
        print(json.dumps(payload, indent=2))
        return

    print("Latest BTC advice")
    print(f"timestamp: {advice.timestamp}")
    print(f"market_price: {advice.market_price:.2f}")
    print(f"regime: {advice.regime}")
    print(f"regime_source: {advice.regime_source} (confidence={advice.regime_confidence:.3f})")
    print(f"model_regime_used: {advice.model_regime_used}")
    print(f"short_probability: {advice.short_probability:.4f}")
    print(f"long_probability: {advice.long_probability:.4f}")
    print(f"action: {advice.action} ({advice.order_action})")
    print(f"decision_reason: {advice.decision_reason}")
    print(f"confidence: {advice.confidence:.4f}")
    print(f"uncertainty_score: {advice.uncertainty_score:.4f}")
    print(f"conformal_short_range: [{advice.conformal_short_lower:.4f}, {advice.conformal_short_upper:.4f}]")
    print(f"conformal_long_range: [{advice.conformal_long_lower:.4f}, {advice.conformal_long_upper:.4f}]")
    print(f"conformal_blocked: {advice.conformal_blocked}")
    print(f"meta_trade_probability: {advice.meta_trade_probability:.4f}")
    print(f"drift_score: {advice.drift_score:.4f}")
    print(f"event_risk_score: {advice.event_risk_score:.4f}")
    print(f"orderbook_imbalance: {advice.orderbook_imbalance:.4f}")
    print(f"flow_imbalance: {advice.flow_imbalance:.4f}")
    print(f"horizon_alignment_score: {advice.horizon_alignment_score:.4f}")
    print(f"expected_net_return_short: {advice.expected_net_return_short:.4%}")
    print(f"expected_net_return_long: {advice.expected_net_return_long:.4%}")
    print(f"recommended_margin_eur: {advice.recommended_margin_eur:.2f}")
    print(f"recommended_notional_eur: {advice.recommended_notional_eur:.2f}")
    print(f"max_loss_if_stop_eur: {advice.max_loss_if_stop_eur:.2f}")
    print(f"estimated_horizon_return: {advice.estimated_horizon_return:.4%}")
    print(f"estimated_horizon_price: {advice.estimated_horizon_price:.2f}")


if __name__ == "__main__":
    main()
