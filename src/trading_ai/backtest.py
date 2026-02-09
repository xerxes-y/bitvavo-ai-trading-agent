from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class Trade:
    side: str
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    gross_return: float
    net_return: float
    pnl_eur: float
    equity_after_eur: float
    hold_bars: int
    entry_slippage_rate: float
    exit_slippage_rate: float
    fill_ratio: float
    participation_rate: float
    entry_latency_bars: int
    exit_latency_bars: int
    position_capital_eur: float
    position_notional_eur: float
    exit_reason: str


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cost-aware long/short backtest from prediction CSV")
    parser.add_argument("--predictions", type=str, required=True)

    parser.add_argument("--enter-threshold", type=float, default=0.60, help="Legacy short threshold")
    parser.add_argument("--short-threshold", type=float, default=None)
    parser.add_argument("--long-threshold", type=float, default=None)
    parser.add_argument("--direction-mode", choices=["short", "long", "both"], default="both")

    parser.add_argument("--stop-loss", type=float, default=0.01)
    parser.add_argument("--take-profit", type=float, default=0.015)
    parser.add_argument("--max-hold-bars", type=int, default=18)

    parser.add_argument("--fee-rate", type=float, default=0.001, help="Per-side fee fraction")
    parser.add_argument("--slippage-rate", type=float, default=0.0003, help="Base per-side slippage")
    parser.add_argument("--spread-rate", type=float, default=0.0002, help="Round-trip spread proxy")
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

    parser.add_argument("--initial-capital", type=float, default=10000.0)
    parser.add_argument("--position-size", type=float, default=1.0, help="Base fraction of equity per trade")
    parser.add_argument("--disable-dynamic-sizing", action="store_true")
    parser.add_argument("--min-position-size", type=float, default=0.10)
    parser.add_argument("--edge-scale-at", type=float, default=0.02)
    parser.add_argument(
        "--disable-meta-filter",
        action="store_true",
        help="Ignore meta_trade_probability/meta_trade_allowed columns",
    )
    parser.add_argument("--meta-min-confidence", type=float, default=0.55)
    parser.add_argument(
        "--max-notional-to-volume",
        type=float,
        default=0.05,
        help="Max position notional as fraction of bar quote volume (needs volume column)",
    )

    parser.add_argument("--output-trades", type=str, default="outputs/backtest_trades.csv")
    parser.add_argument("--output-equity", type=str, default="outputs/equity_curve.csv")
    parser.add_argument("--output-summary", type=str, default="outputs/backtest_summary.json")
    return parser.parse_args()


def _max_drawdown(equity_curve: np.ndarray) -> float:
    if len(equity_curve) == 0:
        return 0.0
    peaks = np.maximum.accumulate(equity_curve)
    dd = (equity_curve - peaks) / peaks
    return float(np.min(dd))


def _effective_slippage(
    base_slippage: float,
    mode: str,
    vol_now: float,
    vol_ref: float,
    vol_slippage_mult: float,
    latency_bars: int,
    latency_vol_mult: float,
    participation: float,
    market_impact_rate: float,
    impact_exponent: float,
    fill_ratio: float,
    queue_penalty_rate: float,
) -> float:
    slip = float(base_slippage)

    if mode == "dynamic" and np.isfinite(vol_now) and np.isfinite(vol_ref) and vol_ref > 1e-12:
        vol_ratio = max(0.0, (vol_now / vol_ref) - 1.0)
        bump = 1.0 + vol_slippage_mult * min(vol_ratio, 3.0)
        slip *= bump

    latency_component = 0.0
    if latency_bars > 0 and np.isfinite(vol_now) and vol_now > 0:
        latency_component = float(latency_vol_mult * vol_now * np.sqrt(float(latency_bars)))

    part = max(0.0, float(participation))
    impact_component = float(max(0.0, market_impact_rate) * (part ** max(0.5, float(impact_exponent))))

    fill_shortfall = float(np.clip(1.0 - max(0.0, min(1.0, fill_ratio)), 0.0, 1.0))
    queue_component = float(max(0.0, queue_penalty_rate) * fill_shortfall)

    total = slip + latency_component + impact_component + queue_component
    return float(max(0.0, total))


def _pick_side(
    p_short: float,
    p_long: float,
    short_thr: float,
    long_thr: float,
    direction_mode: str,
) -> Tuple[str, float]:
    short_edge = p_short - short_thr
    long_edge = p_long - long_thr

    short_ok = short_edge >= 0 and direction_mode in {"short", "both"}
    long_ok = long_edge >= 0 and direction_mode in {"long", "both"}

    if short_ok and long_ok:
        if short_edge >= long_edge:
            return "short", float(short_edge)
        return "long", float(long_edge)
    if short_ok:
        return "short", float(short_edge)
    if long_ok:
        return "long", float(long_edge)
    return "hold", 0.0


def run_backtest(
    *,
    df: pd.DataFrame,
    short_threshold: float,
    long_threshold: float,
    direction_mode: str,
    stop_loss: float,
    take_profit: float,
    max_hold_bars: int,
    fee_rate: float,
    slippage_rate: float,
    spread_rate: float,
    execution_mode: str,
    vol_slippage_mult: float,
    entry_latency_bars: int,
    exit_latency_bars: int,
    latency_vol_mult: float,
    market_impact_rate: float,
    impact_exponent: float,
    queue_penalty_rate: float,
    min_fill_ratio: float,
    borrow_rate_per_bar: float,
    initial_capital: float,
    position_size: float,
    dynamic_sizing: bool,
    min_position_size: float,
    edge_scale_at: float,
    use_meta_filter: bool,
    meta_min_confidence: float,
    max_notional_to_volume: float,
) -> Tuple[List[Trade], np.ndarray]:
    required = {"timestamp", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Predictions CSV missing columns: {sorted(missing)}")

    data = df.copy().sort_values("timestamp").reset_index(drop=True)
    data["close"] = pd.to_numeric(data["close"], errors="coerce")

    if "p_short" in data.columns:
        data["p_short"] = pd.to_numeric(data["p_short"], errors="coerce")
    elif "p_ensemble" in data.columns:
        data["p_short"] = pd.to_numeric(data["p_ensemble"], errors="coerce")
    else:
        raise ValueError("Predictions must include p_short or p_ensemble")

    if "p_long" in data.columns:
        data["p_long"] = pd.to_numeric(data["p_long"], errors="coerce")
    else:
        data["p_long"] = 1.0 - data["p_short"]

    if "enter_threshold_short" in data.columns:
        data["enter_threshold_short"] = pd.to_numeric(data["enter_threshold_short"], errors="coerce")
    else:
        data["enter_threshold_short"] = float(short_threshold)

    if "enter_threshold_long" in data.columns:
        data["enter_threshold_long"] = pd.to_numeric(data["enter_threshold_long"], errors="coerce")
    else:
        data["enter_threshold_long"] = float(long_threshold)

    if "volume" in data.columns:
        data["volume"] = pd.to_numeric(data["volume"], errors="coerce")
    if "meta_trade_probability" in data.columns:
        data["meta_trade_probability"] = pd.to_numeric(data["meta_trade_probability"], errors="coerce")
    if "meta_trade_allowed" in data.columns:
        data["meta_trade_allowed"] = pd.to_numeric(data["meta_trade_allowed"], errors="coerce")

    data = data.dropna(subset=["close", "p_short", "p_long"]).reset_index(drop=True)
    if len(data) == 0:
        return [], np.asarray([initial_capital], dtype=float)

    ret = data["close"].pct_change()
    vol = ret.rolling(30).std()
    vol_ref = float(vol.dropna().median()) if vol.notna().any() else 0.0

    in_pos = False
    side = "hold"
    entry_idx: Optional[int] = None
    entry_price = 0.0
    entry_exec_price = 0.0
    entry_slip = 0.0
    entry_fill_ratio = 1.0
    entry_participation = 0.0
    pos_capital = 0.0
    pos_notional = 0.0

    equity = float(initial_capital)
    equity_curve = [equity]
    trades: List[Trade] = []

    spread_side = max(0.0, spread_rate) / 2.0

    for i in range(len(data)):
        price = float(data.loc[i, "close"])
        p_short = float(data.loc[i, "p_short"])
        p_long = float(data.loc[i, "p_long"])
        row_short_thr = (
            float(data.loc[i, "enter_threshold_short"])
            if np.isfinite(data.loc[i, "enter_threshold_short"])
            else short_threshold
        )
        row_long_thr = (
            float(data.loc[i, "enter_threshold_long"])
            if np.isfinite(data.loc[i, "enter_threshold_long"])
            else long_threshold
        )

        vol_now = float(vol.iloc[i]) if np.isfinite(vol.iloc[i]) else vol_ref
        bar_quote_volume = np.nan
        if "volume" in data.columns and np.isfinite(data.loc[i, "volume"]):
            bar_quote_volume = float(data.loc[i, "volume"]) * price

        if not in_pos:
            if equity <= 0:
                continue

            pick_side, edge = _pick_side(
                p_short=p_short,
                p_long=p_long,
                short_thr=row_short_thr,
                long_thr=row_long_thr,
                direction_mode=direction_mode,
            )
            if pick_side == "hold":
                continue

            if use_meta_filter:
                if "meta_trade_allowed" in data.columns and np.isfinite(data.loc[i, "meta_trade_allowed"]):
                    if int(data.loc[i, "meta_trade_allowed"]) == 0:
                        continue
                elif "meta_trade_probability" in data.columns and np.isfinite(data.loc[i, "meta_trade_probability"]):
                    if float(data.loc[i, "meta_trade_probability"]) < meta_min_confidence:
                        continue

            if dynamic_sizing:
                edge_conf = float(np.clip(edge / max(1e-8, edge_scale_at), 0.0, 1.0))
                prob_gap = float(abs(p_long - p_short))
                gap_conf = float(np.clip(prob_gap / 0.3, 0.0, 1.0))
                size_factor = edge_conf * gap_conf
                if size_factor > 0:
                    size_factor = float(np.clip(size_factor, min_position_size, 1.0))
            else:
                size_factor = 1.0

            desired_notional = equity * position_size * size_factor
            if desired_notional <= 1e-9:
                continue

            fill_ratio = 1.0
            if max_notional_to_volume > 0 and np.isfinite(bar_quote_volume) and bar_quote_volume > 0:
                liquidity_cap = bar_quote_volume * max_notional_to_volume
                fill_ratio = min(1.0, liquidity_cap / max(desired_notional, 1e-12))
            fill_ratio = float(np.clip(fill_ratio, 0.0, 1.0))
            if fill_ratio < max(0.0, min(1.0, min_fill_ratio)):
                continue

            pos_notional_try = desired_notional * fill_ratio
            pos_capital_try = pos_notional_try

            if pos_capital_try <= 1e-9:
                continue

            participation = (
                float(pos_notional_try / bar_quote_volume)
                if np.isfinite(bar_quote_volume) and bar_quote_volume > 0
                else 0.0
            )
            slip_now = _effective_slippage(
                slippage_rate,
                execution_mode,
                vol_now,
                vol_ref,
                vol_slippage_mult,
                entry_latency_bars,
                latency_vol_mult,
                participation,
                market_impact_rate,
                impact_exponent,
                fill_ratio,
                queue_penalty_rate,
            )

            in_pos = True
            side = pick_side
            entry_idx = i
            entry_price = price
            entry_slip = slip_now
            entry_fill_ratio = fill_ratio
            entry_participation = participation
            pos_capital = pos_capital_try
            pos_notional = pos_notional_try

            if side == "long":
                entry_exec_price = price * (1.0 + entry_slip + spread_side)
            else:
                entry_exec_price = price * (1.0 - entry_slip - spread_side)
            continue

        if entry_idx is None:
            raise RuntimeError("State error: in_pos=True with no entry_idx")

        bars_held = i - entry_idx

        exit_fill_ratio = 1.0
        if max_notional_to_volume > 0 and np.isfinite(bar_quote_volume) and bar_quote_volume > 0:
            liquidity_cap_exit = bar_quote_volume * max_notional_to_volume
            exit_fill_ratio = min(1.0, liquidity_cap_exit / max(pos_notional, 1e-12))
            # Forced exits still happen, but low available liquidity increases slippage.
            exit_fill_ratio = max(0.05, float(exit_fill_ratio))
        exit_participation = (
            float(pos_notional / bar_quote_volume)
            if np.isfinite(bar_quote_volume) and bar_quote_volume > 0
            else 0.0
        )
        slip_now = _effective_slippage(
            slippage_rate,
            execution_mode,
            vol_now,
            vol_ref,
            vol_slippage_mult,
            exit_latency_bars,
            latency_vol_mult,
            exit_participation,
            market_impact_rate,
            impact_exponent,
            exit_fill_ratio,
            queue_penalty_rate,
        )

        if side == "long":
            exit_exec_price = price * (1.0 - slip_now - spread_side)
            gross_return = (exit_exec_price - entry_exec_price) / entry_exec_price
        else:
            exit_exec_price = price * (1.0 + slip_now + spread_side)
            gross_return = (entry_exec_price - exit_exec_price) / entry_exec_price

        exit_reason = None
        if gross_return <= -abs(stop_loss):
            exit_reason = "stop_loss"
        elif gross_return >= abs(take_profit):
            exit_reason = "take_profit"
        elif bars_held >= max_hold_bars:
            exit_reason = "time_exit"
        elif i == len(data) - 1:
            exit_reason = "end_of_data"

        if exit_reason is None:
            continue

        borrow_cost = max(0.0, borrow_rate_per_bar) * max(1, bars_held) if side == "short" else 0.0
        net_return = gross_return - 2.0 * fee_rate - borrow_cost

        pnl_eur = pos_capital * net_return
        equity = max(0.0, equity + pnl_eur)

        trades.append(
            Trade(
                side=side,
                entry_time=str(data.loc[entry_idx, "timestamp"]),
                exit_time=str(data.loc[i, "timestamp"]),
                entry_price=entry_price,
                exit_price=price,
                gross_return=float(gross_return),
                net_return=float(net_return),
                pnl_eur=float(pnl_eur),
                equity_after_eur=float(equity),
                hold_bars=int(bars_held),
                entry_slippage_rate=float(entry_slip),
                exit_slippage_rate=float(slip_now),
                fill_ratio=float(min(entry_fill_ratio, exit_fill_ratio)),
                participation_rate=float(max(entry_participation, exit_participation)),
                entry_latency_bars=int(max(0, entry_latency_bars)),
                exit_latency_bars=int(max(0, exit_latency_bars)),
                position_capital_eur=float(pos_capital),
                position_notional_eur=float(pos_notional),
                exit_reason=exit_reason,
            )
        )
        equity_curve.append(equity)

        in_pos = False
        side = "hold"
        entry_idx = None
        entry_price = 0.0
        entry_exec_price = 0.0
        entry_slip = 0.0
        entry_fill_ratio = 1.0
        entry_participation = 0.0
        pos_capital = 0.0
        pos_notional = 0.0

    return trades, np.asarray(equity_curve, dtype=float)


def summarize(trades: List[Trade], equity_curve: np.ndarray, initial_capital: float) -> dict:
    if not trades:
        return {
            "initial_capital_eur": float(initial_capital),
            "final_capital_eur": float(initial_capital),
            "net_profit_eur": 0.0,
            "trades": 0,
            "trades_long": 0,
            "trades_short": 0,
            "win_rate": 0.0,
            "avg_trade_return": 0.0,
            "avg_trade_pnl_eur": 0.0,
            "median_trade_pnl_eur": 0.0,
            "avg_fill_ratio": 0.0,
            "avg_participation_rate": 0.0,
            "total_pnl": 0.0,
            "max_drawdown": 0.0,
        }

    net_returns = np.asarray([t.net_return for t in trades], dtype=float)
    pnl_eur = np.asarray([t.pnl_eur for t in trades], dtype=float)
    fill_ratios = np.asarray([t.fill_ratio for t in trades], dtype=float)
    participation = np.asarray([t.participation_rate for t in trades], dtype=float)
    wins = np.sum(net_returns > 0)
    final_capital = float(equity_curve[-1]) if len(equity_curve) else float(initial_capital)
    gross_profit = float(np.sum(pnl_eur[pnl_eur > 0]))
    gross_loss = float(np.abs(np.sum(pnl_eur[pnl_eur < 0])))
    profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    sides = pd.Series([t.side for t in trades])

    return {
        "initial_capital_eur": float(initial_capital),
        "final_capital_eur": final_capital,
        "net_profit_eur": float(final_capital - initial_capital),
        "trades": int(len(trades)),
        "trades_long": int((sides == "long").sum()),
        "trades_short": int((sides == "short").sum()),
        "win_rate": float(wins / len(trades)),
        "avg_trade_return": float(np.mean(net_returns)),
        "avg_trade_pnl_eur": float(np.mean(pnl_eur)),
        "median_trade_pnl_eur": float(np.median(pnl_eur)),
        "avg_fill_ratio": float(np.mean(fill_ratios)),
        "avg_participation_rate": float(np.mean(participation)),
        "total_pnl": float((final_capital / initial_capital) - 1.0),
        "profit_factor": profit_factor,
        "max_drawdown": _max_drawdown(equity_curve),
    }


def main() -> None:
    args = _parse_args()
    if args.initial_capital <= 0:
        raise ValueError("--initial-capital must be > 0")
    if not (0 < args.position_size <= 1):
        raise ValueError("--position-size must be in (0, 1]")
    if args.entry_latency_bars < 0 or args.exit_latency_bars < 0:
        raise ValueError("--entry-latency-bars and --exit-latency-bars must be >= 0")
    if not (0 < args.min_fill_ratio <= 1):
        raise ValueError("--min-fill-ratio must be in (0, 1]")

    pred_path = Path(args.predictions)
    if not pred_path.exists():
        raise FileNotFoundError(f"Prediction file not found: {pred_path}")

    df = pd.read_csv(pred_path)

    short_threshold = float(args.short_threshold) if args.short_threshold is not None else float(args.enter_threshold)
    long_threshold = float(args.long_threshold) if args.long_threshold is not None else short_threshold

    trades, equity_curve = run_backtest(
        df=df,
        short_threshold=short_threshold,
        long_threshold=long_threshold,
        direction_mode=args.direction_mode,
        stop_loss=args.stop_loss,
        take_profit=args.take_profit,
        max_hold_bars=args.max_hold_bars,
        fee_rate=args.fee_rate,
        slippage_rate=args.slippage_rate,
        spread_rate=args.spread_rate,
        execution_mode=args.execution_mode,
        vol_slippage_mult=args.vol_slippage_mult,
        entry_latency_bars=args.entry_latency_bars,
        exit_latency_bars=args.exit_latency_bars,
        latency_vol_mult=args.latency_vol_mult,
        market_impact_rate=args.market_impact_rate,
        impact_exponent=args.impact_exponent,
        queue_penalty_rate=args.queue_penalty_rate,
        min_fill_ratio=args.min_fill_ratio,
        borrow_rate_per_bar=args.borrow_rate_per_bar,
        initial_capital=args.initial_capital,
        position_size=args.position_size,
        dynamic_sizing=not args.disable_dynamic_sizing,
        min_position_size=args.min_position_size,
        edge_scale_at=args.edge_scale_at,
        use_meta_filter=not args.disable_meta_filter,
        meta_min_confidence=args.meta_min_confidence,
        max_notional_to_volume=args.max_notional_to_volume,
    )

    summary = summarize(trades, equity_curve, initial_capital=args.initial_capital)

    output_path = Path(args.output_trades)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if trades:
        trades_df = pd.DataFrame([t.__dict__ for t in trades])
    else:
        trades_df = pd.DataFrame(
            columns=[
                "side",
                "entry_time",
                "exit_time",
                "entry_price",
                "exit_price",
                "gross_return",
                "net_return",
                "pnl_eur",
                "equity_after_eur",
                "hold_bars",
                "entry_slippage_rate",
                "exit_slippage_rate",
                "fill_ratio",
                "participation_rate",
                "entry_latency_bars",
                "exit_latency_bars",
                "position_capital_eur",
                "position_notional_eur",
                "exit_reason",
            ]
        )

    trades_df.to_csv(output_path, index=False)

    equity_path = Path(args.output_equity)
    equity_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"trade_index": np.arange(len(equity_curve)), "equity_eur": equity_curve}).to_csv(
        equity_path,
        index=False,
    )

    summary_path = Path(args.output_summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Backtest summary")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"{k}: {v:.6f}")
        else:
            print(f"{k}: {v}")
    print(f"Saved trades: {output_path}")
    print(f"Saved equity curve: {equity_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
