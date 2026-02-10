# Bitvavo Trading AI Agent

Practical crypto signal system for Bitvavo with:
- ML + Deep Learning
- Long and short prediction
- Multi-timeframe features (`1m + 5m + 1h`)
- Live order book + trade-flow microstructure filter
- Live event/news API risk feed (TradingEconomics + CryptoCompare)
- Triple-barrier labeling (better targets)
- Meta-model trade filter (`trade` vs `skip`)
- Drift detection + optional auto-retrain
- Closed-loop feedback memory (paper-settled signal outcomes)
- Adaptive threshold controller (tighten/loosen from recent quality)
- Risk governor cooldown (drawdown/loss-streak kill switch)
- Purged + embargo walk-forward validation (less leakage)
- Auto hyperparameter tuner (search by OOS return)
- Risk-aware multi-objective tuner (return + drawdown + volatility + turnover + profit factor)
- Regime-specialist model router (`trend_up`, `trend_down`, `high_vol`, `range`)
- Learned regime classifier (ML router input, heuristic fallback)
- Fee/slippage-aware decisions and backtesting with latency/partial-fill/impact model
- Quantile return models (mean + q10/q50/q90 tail-risk estimates)
- Model diversity stack (LR + Tree + LSTM + Temporal CNN)
- Champion/challenger deployment gate for safer promotion

Important:
- No strategy can guarantee profit.
- Always paper trade first.
- Use strict risk limits.

## Model Architecture (Level by Level)

This is the exact model hierarchy used in the agent.

### Level 0: Data + Feature Layer
- Inputs:
  - OHLCV candles from Bitvavo/CSV across multi-timeframes (`1m`, `5m`, `1h`).
  - Optional live context: order book, trades, macro/news feeds.
- Output:
  - One synchronized feature matrix for all downstream models.

### Level 1: Base Direction Models (Short and Long, trained separately)
- Classical tabular branch:
  - `LogisticRegression`
  - `RandomForest` (model diversity)
- Deep temporal branch:
  - `LSTM`
  - `Temporal CNN`
- Output:
  - Raw directional probabilities for short and long.

### Level 2: Ensemble + Calibration + Meta-Stacker
- Weighted blend combines classical and deep branches.
- Isotonic calibration adjusts probability quality.
- Strict stacker (logistic meta-model) uses base model outputs + disagreement features:
  - `p_ml`, `p_dl`, `p_base`, branch gaps/disagreement.
- Output:
  - Final `p_short` and `p_long` used by signal logic.

### Level 3: Utility + Return + Uncertainty Layer
- Utility-aware targets can be used (`pnl_utility`):
  - label is positive only when expected move clears fees/borrow.
- Return models predict:
  - mean + quantiles (`q10`, `q50`, `q90`) for short/long.
- Uncertainty models:
  - MC-dropout std + model disagreement.
  - Conformal prediction interval gate around probabilities.
- Output:
  - Expected net edge and uncertainty bounds.

### Level 4: Regime Layer
- Regime classifier predicts: `trend_up`, `trend_down`, `high_vol`, `range`.
- Optional regime-specialist models can replace base models for the active regime.
- Regime-specific thresholds/risk multipliers are applied.

### Level 5: Decision + Risk Gate Layer
- Action candidate: `long`, `short`, or `hold` from probability + expected net edge.
- Trade is blocked by any active gate:
  - conformal gate
  - tail-risk (`q10`) gate
  - uncertainty/separation gate
  - horizon-consensus gate
  - meta-filter gate
  - drift gate
  - microstructure gate
  - event/news risk gate
- Position sizing is dynamic from edge, uncertainty, and regime risk.

### Level 6: Feedback + Adaptation Layer
- Monitor logs signal outcomes into execution ledger.
- Adaptive thresholds tighten/loosen based on recent realized quality.
- Risk governor can force cooldown on drawdown/loss streak.
- Auto-retrain can trigger after persistent drift.
- Champion/challenger gate controls promotion of new models.

## What We Predict From Data (Plain Language)

This system does **not** mainly try to guess an exact future Bitcoin price.
It tries to answer a trading question:

- If we open a trade now, is **short** likely to be profitable after costs?
- If we open a trade now, is **long** likely to be profitable after costs?
- If neither side is strong enough, we should **hold**.

### What data goes in

- Price candles (`open/high/low/close/volume`) from one or more timeframes.
- Engineered features (returns, volatility, momentum, trend, multi-timeframe context).
- Optional live context at decision time:
  - order book / trade flow
  - macro event calendar + crypto news risk

### What labels are used during training

The model learns from historical outcomes using one of two target styles:

1. `direction` target  
Label = 1 if price moved enough in the chosen direction over horizon.

2. `pnl_utility` target (recommended)  
Label = 1 only if the trade would have had positive edge **after**:
- fees
- slippage
- short borrow/funding cost (for short side)

So in `pnl_utility`, we train directly for tradable edge, not only direction accuracy.

### What the model outputs

For each new timestamp, it produces:

- `p_short`: probability short setup is valid
- `p_long`: probability long setup is valid
- expected return stats (`mean`, `q10`, `q50`, `q90`)
- uncertainty stats (MC-dropout, disagreement, conformal interval)

Then gates decide:
- `sell` (short)
- `buy` (long)
- `hold`

### Why this is better than only price prediction

- A pure price forecast can be directionally right but still lose money after costs.
- This pipeline is built to optimize **net tradable outcome** and risk-filter bad setups.

## What We Implemented

1. Dual-direction prediction
- Separate models for short and long.
- Ensemble of `LogisticRegression` + `LSTM`.

2. Multi-timeframe brain
- Base timeframe (`--interval`, usually `5m`).
- Extra timeframes (`--aux-intervals`, default `1m,1h`).
- Features from all timeframes are merged into one model input.

3. Order book + flow intelligence
- Pulls live book/trade snapshots during advice/monitor runs.
- Computes `orderbook_imbalance`, `flow_imbalance`, spread, and weighted pressure.
- Blocks trades when microstructure strongly conflicts with model direction.

4. Triple-barrier labels
- Training targets can use `take-profit / stop-loss / time barrier`.
- Better than fixed-horizon labels in noisy markets.

5. Meta-model trade filter
- Second model predicts if a candidate trade is likely profitable after costs.
- Can block low-quality trades even when primary model says buy/sell.

6. Drift detection
- Compares live feature distribution vs training reference.
- Can block trades when drift is high.
- Monitor can auto-retrain after persistent drift.

7. Execution realism
- Backtest includes fees, slippage, spread, liquidity cap.
- Also models latency penalty, market impact curve, queue penalty, and partial fills.

8. Periodic signal monitor
- Re-checks market on a schedule.
- Emits `buy/sell/hold` with reason and risk sizing.

9. Event/news risk filter (API feed)
- Macro calendar feed from TradingEconomics API (`guest:guest` supported).
- Crypto headline feed from CryptoCompare News API.
- Produces `event_risk_score` and can force `hold` around high-risk windows.

10. Closed-loop feedback memory
- Monitor tracks emitted long/short signals.
- After a delay window, it settles each signal with realized net return (fees/slippage/borrow included).
- Keeps a rolling memory used for self-tuning and risk control.

11. Adaptive threshold controller
- Uses rolling signal quality (`win_rate`, `avg_net_return`) per side.
- Automatically tightens thresholds when quality degrades.
- Loosens thresholds when quality is consistently strong.

12. Risk governor cooldown
- Tracks paper equity, drawdown, and consecutive losses.
- If drawdown/loss streak breaches limits, it blocks new trades for N runs.
- Prevents overtrading during adverse conditions.

13. Purged + embargo validation
- Training and walk-forward now support `--purge-bars` and `--embargo-bars`.
- This reduces leakage around split boundaries.

14. Auto tuner
- `trading_ai.tune` runs multiple purged walk-forward trials.
- Chooses best hyperparameters by out-of-sample score and saves `best_params.json`.

15. Regime router
- Optional specialist models per market regime.
- Advice/monitor auto-selects specialist models and reports `model_regime_used`.

16. Learned regime detector
- Trains a multi-class regime classifier from features (`trend_up`, `trend_down`, `high_vol`, `range`).
- Advice uses learned regime when confidence is good, otherwise falls back to heuristic regime.

17. Quantile return forecaster
- Trains return models for short/long to estimate `mean`, `q10`, `q50`, `q90`.
- Advice blocks trades when tail-risk (`q10`) is too negative.

18. Model diversity ensemble
- Adds `RandomForest` (tabular diversity) and `Temporal CNN` (sequence diversity).
- Final probability blends classical and deep families, then a meta-stacker refines it.

19. Conformal uncertainty gate
- Builds calibrated uncertainty intervals around final probabilities.
- Blocks trades when probability lower-bound does not clear threshold.

20. Execution ledger feedback
- Monitor writes settled real outcomes to an execution ledger JSONL.
- Train can consume this ledger to strengthen the meta-filter on real outcomes.

21. Champion/challenger promotion
- Agent computes a candidate score from walk-forward/backtest/advice metrics.
- Optional champion gate promotes only when score improves and risk gates pass.

## How One Full Cycle Works

`main.py` runs these steps in order:

1. Train models (`trading_ai.train`)
2. Walk-forward evaluation (`trading_ai.walkforward`)
3. Backtest (`trading_ai.backtest`)
4. Live advice (`trading_ai.advice`)
5. Create final report (`agent_report.json`, `agent_report.md`)

## System Diagram

```mermaid
flowchart TD
    L0["Level 0: Data + Multi-timeframe Features"] --> L1["Level 1: Base Models (LR/RF + LSTM/TCN)"]
    L1 --> L2["Level 2: Ensemble + Calibration + Stacker"]
    L2 --> L3["Level 3: Utility/Returns + Uncertainty/Conformal"]
    L3 --> L4["Level 4: Regime Router (base or specialist)"]
    L4 --> L5["Level 5: Decision + Risk Gates + Dynamic Sizing"]
    L5 --> L6["Level 6: Signal + Monitor + Feedback"]
    L6 --> L0

    X1["Live Context: Order Book + Trade Flow"] --> L5
    X2["Live Context: Event/News API"] --> L5
    L6 --> R1["Artifacts: reports, logs, execution ledger"]
```

```mermaid
flowchart TD
    A0["Per Direction (Short or Long)"] --> A1["Classical Branch: LR + RF"]
    A0 --> A2["Deep Branch: LSTM + TCN"]
    A1 --> A3["Weighted Ensemble"]
    A2 --> A3
    A3 --> A4["Isotonic Calibration"]
    A4 --> A5["Meta-Stacker"]
    A5 --> A6["Final Probability p(direction)"]
    A6 --> A7["Conformal Interval + Threshold Check"]
    A7 --> A8["Pass to Global Decision Layer"]
```

## How Many Processes Run?

For `python3 main.py ...`:
- You start 1 process.
- It spawns short-lived child processes for train/walk-forward/backtest/advice.
- They run sequentially, not all at once.

For monitor mode:
- `trading_ai.monitor` is 1 long-running process.
- If `--auto-retrain` is enabled and drift persists, monitor temporarily spawns a training subprocess.

## Do You Need a GPU Server?

Short answer: No.

- CPU is enough for this project.
- GPU is optional and only helps train the LSTM faster.
- Inference and monitoring run fine on CPU.

Recommended hardware:
- Minimum: 4 CPU cores, 8 GB RAM
- Better: 8 CPU cores, 16 GB RAM
- GPU: optional (use if you increase dataset size and epochs a lot)

## Setup

```bash
cd "/Users/khashayar/Documents/New project"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Everything (One Command)

This is the main command for your `EUR 10,000` scenario:

```bash
cd "/Users/khashayar/Documents/New project"
python3 main.py \
  --market BTC-EUR \
  --interval 5m \
  --aux-intervals 1m,1h \
  --label-method triple_barrier \
  --tb-take-profit 0.01 \
  --tb-stop-loss 0.01 \
  --limit 5000 \
  --wf-limit 8000 \
  --account-balance 10000 \
  --risk-per-trade 0.01 \
  --leverage 2 \
  --meta-min-confidence 0.55 \
  --drift-threshold 0.55 \
  --event-provider tradingeconomics \
  --news-provider cryptocompare \
  --purge-bars 6 \
  --embargo-bars 2 \
  --enable-regime-models \
  --auto-tune \
  --tune-trials 12 \
  --enable-champion-gate \
  --champion-dir models/champion \
  --entry-latency-bars 1 \
  --exit-latency-bars 1 \
  --max-uncertainty 0.45
```

Main outputs:
- `outputs/agent/agent_report.json`
- `outputs/agent/agent_report.md`
- `outputs/agent/latest_advice.json`

## Run Periodic Signals (With Optional Auto-Retrain)

```bash
cd "/Users/khashayar/Documents/New project"
PYTHONPATH=src python3 -m trading_ai.monitor \
  --model-dir models/agent \
  --market BTC-EUR \
  --interval 5m \
  --aux-intervals 1m,1h \
  --poll-seconds 300 \
  --signal-mode opportunity \
  --account-balance 10000 \
  --risk-per-trade 0.01 \
  --stop-loss 0.01 \
  --leverage 2 \
  --fee-rate 0.001 \
  --slippage-rate 0.0003 \
  --min-net-edge 0.0005 \
  --meta-min-confidence 0.55 \
  --drift-threshold 0.55 \
  --event-provider tradingeconomics \
  --event-api-key guest:guest \
  --news-provider cryptocompare \
  --adaptive-thresholds \
  --adaptive-window-trades 60 \
  --adaptive-min-trades 12 \
  --adaptive-step 0.01 \
  --adaptive-max-shift 0.08 \
  --risk-governor \
  --max-rolling-drawdown 0.08 \
  --max-consecutive-losses 4 \
  --cooldown-runs 6 \
  --state-file outputs/agent/monitor_state.json \
  --execution-ledger-file outputs/agent/execution_ledger.jsonl \
  --auto-retrain \
  --drift-persist-runs 3 \
  --retrain-cooldown-runs 24 \
  --log-file outputs/signal_log.jsonl
```

## How To Read a Signal

From advice/monitor JSON:

- `action` / `order_action`:
  - `long` / `buy`
  - `short` / `sell`
  - `hold`
- `expected_net_return_selected`:
  - Expected edge after fees/slippage.
  - If not positive enough, system should hold.
- `meta_trade_probability`:
  - Confidence from meta-model that trade quality is good.
- `drift_score` and `drift_flag`:
  - High drift means market changed vs training distribution.
- `orderbook_imbalance` and `flow_imbalance`:
  - Real-time microstructure pressure from book and trades.
- `event_risk_score`, `next_event_name`, `news_risk_score`:
  - Live API-based macro/news risk context.
- `model_regime_used`:
  - Which model family was used (`base` or specific regime model).
- `effective_short_threshold`, `effective_long_threshold`:
  - Thresholds actually used this run (after adaptive shift).
- `paper_drawdown`, `paper_loss_streak`, `risk_lock_active`:
  - Real-time risk governor state from feedback memory.
- `recommended_margin_eur`, `recommended_notional_eur`:
  - Suggested position size after risk controls.

## Useful Single Modules

Train:
```bash
PYTHONPATH=src python3 -m trading_ai.train --market BTC-EUR --interval 5m --aux-intervals 1m,1h --limit 5000 --output-dir models/agent
```

Walk-forward:
```bash
PYTHONPATH=src python3 -m trading_ai.walkforward --market BTC-EUR --interval 5m --aux-intervals 1m,1h --limit 8000 --output-dir models/agent_walkforward
```

Advice now:
```bash
PYTHONPATH=src python3 -m trading_ai.advice --model-dir models/agent --market BTC-EUR --interval 5m --aux-intervals 1m,1h --json
```

Auto-tune only:
```bash
PYTHONPATH=src python3 -m trading_ai.tune \
  --market BTC-EUR \
  --interval 5m \
  --aux-intervals 1m,1h \
  --trials 12 \
  --purge-bars 6 \
  --embargo-bars 2 \
  --output-dir models/agent_tune
```

## Safety Checklist

- Start with paper trading.
- Keep leverage low.
- Keep `risk-per-trade` small (for example `0.5%` to `1%`).
- Stop live trading if drift stays high or model performance degrades.
