# Work Stream 5: Backtesting + Storage (SQLite Event Sourcing)

## Goal
Build a backtesting framework that can replay historical predictions, compare model versions, and compute realistic P&L including fees and slippage.

## Context
The system has 14,652 predictions logged but NO way to test model changes before deploying. Changes are shipped blind. This work stream fixes that.

## What To Build

### 1. `storage/snapshots_db.py`
SQLite-based event store for poll-cycle snapshots:

Schema per snapshot row:
- ts (timestamp)
- market_ticker, event_ticker, sport
- yes_bid, yes_ask, no_bid, no_ask, volume, open_interest
- p0_home (reference probability from sportsbook)
- p0_source, s_logit (dispersion)
- score_diff, seconds_remaining (if in-play)
- p_model_raw, p_model_cal (model outputs)
- ev_yes, ev_no, chosen_side, ev_best
- model_version (string tag)

Functions:
- insert_snapshot(...)
- query_snapshots(sport=None, start=None, end=None) → DataFrame or list
- get_snapshot_by_market(market_ticker, ts_range) → list

### 2. `backtest/replay.py`
Deterministic replay engine:
- Input: list of snapshots + a model function + an alert policy function
- Output: list of simulated alerts with entry prices
- Must be deterministic: same inputs → same outputs
- Supports swapping model functions to compare versions

```python
def replay(
    snapshots: list[dict],
    model_fn: Callable,        # (snapshot) → p_model
    alert_fn: Callable,        # (snapshot, p_model) → alert or None
    fee_fn: Callable,          # (price) → fee
) -> list[SimulatedAlert]:
```

### 3. `backtest/metrics.py`
Compute evaluation metrics:

Probability quality:
- Log loss: LL = -(1/N) Σ [y_i ln(p_i) + (1-y_i) ln(1-p_i)]
- Brier score: BS = (1/N) Σ (p_i - y_i)²
- Calibration curve data (bucket predictions into deciles, compare predicted vs actual)

Trading quality:
- Realized ROI (net of fees)
- Expected ROI (sum of EV)
- Win rate
- Average profit per winning/losing trade

Model comparison:
- Paired log-loss difference: d_i = LL_benchmark_i - LL_model_i
- z-score: z = mean(d) / (std(d)/√N)
- Minimum N guidelines: ≥300 for log-loss, ≥500 for ROI

### 4. `backtest/report.py`
Generate human-readable report:
- Summary stats (N, win rate, ROI, log loss, Brier)
- Calibration curve (text-based or data for plotting)
- Breakdown by sport, by time bucket
- Comparison between model versions
- Output as markdown

### 5. `backtest/fill_model.py`
Conservative fill simulator:
- Assume taker at ask at alert time
- Hold to settlement (no early exits)
- Pay fee per Kalshi formula
- Per-contract P&L:
  - Win: 1 - y_a - fee(1, y_a)
  - Lose: -(y_a + fee(1, y_a))

### 6. `tests/test_backtest_smoke.py`
- Can ingest the included predictions_sample.json
- Replay produces deterministic output
- Metrics compute without errors
- Report generates valid markdown
- P&L calculation is correct for known win/loss scenarios

## Reference Files (included for context)
- `predictions_sample.json` — 200 recent predictions (actual system output)
- `predictions_log.py` — current logging approach
- `paper_trading_stats.py` — current stats tracking (has bugs)
- `performance_report.py` — current reporting
- `config.py` — current config

## Success Criteria
- Can ingest existing predictions.json and produce a report
- Can replay snapshots and reproduce alerts deterministically
- Computes P&L using taker ask + fee model
- All metrics calculate correctly on synthetic test data
- Report is human-readable markdown

## Important
- Create files in `storage/` and `backtest/` directories
- Include `__init__.py` files
- SQLite for storage (no external dependencies beyond stdlib + sqlite3)
- The fill model should use the fee formula from Work Stream 1 (but implement it standalone here too for independence)
- Pandas is OK for metrics/reporting if desired, but not required
