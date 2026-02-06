# Work Stream 6: Outcome Tracker v2 (Settle via Kalshi Result)

## Goal
Fix outcome reconciliation by settling predictions directly from Kalshi's market/event API (which returns `result` when settled), instead of the current fragile ESPN-based approach that has known bugs.

## The Current Bug
The current outcome_tracker.py has a critical bug: predictions.json shows 501 outcomes ALL marked `true` for the SAME matchup (Bucks vs Celtics duplicated 501 times). Meanwhile the daily digest reports 1W-500L. The outcome reconciliation is broken — it's either duplicating records or misassigning outcomes.

## What To Build

### 1. `outcomes/kalshi_settlement_tracker.py`
Poll Kalshi for settlement results:
- For each unsettled prediction, check if the Kalshi market has settled
- Kalshi API: GET /markets/{market_ticker} returns `result` field when status=settled
- Result will be "yes" or "no"
- Map result back to prediction: did our recommended side win?

```python
@dataclass
class SettlementResult:
    market_ticker: str
    status: str          # "open", "closed", "settled"
    result: str | None   # "yes", "no", or None if not settled
    settled_at: str | None

async def check_settlements(market_tickers: list[str]) -> list[SettlementResult]:
    """Batch-check Kalshi markets for settlement."""
    ...

def resolve_prediction(prediction: dict, settlement: SettlementResult) -> dict:
    """Given a prediction and its settlement, determine if we won or lost.
    
    Logic:
    - If prediction action was BUY_YES and result is "yes" → win
    - If prediction action was BUY_YES and result is "no" → loss
    - If prediction action was BUY_NO and result is "no" → win
    - If prediction action was BUY_NO and result is "yes" → loss
    """
    ...
```

### 2. `outcomes/reconcile.py`
Batch reconciliation with sanity checks:
- Load unsettled predictions from predictions log
- Group by market_ticker (deduplicate API calls)
- Check settlements
- Update predictions with outcome
- SANITY CHECKS:
  - Flag if >10 predictions share same market_ticker (likely logging bug)
  - Flag if >50% of predictions in a batch have same outcome (likely systematic error)
  - Log reconciliation summary: N checked, N settled, N still open, N flagged

### 3. `outcomes/daily_stats.py`
Compute daily/weekly/all-time stats from settled predictions:
- Win/Loss/Pending counts
- Win rate overall and by sport
- Calibration: predicted probability vs actual outcome rate (bucketed)
- Theoretical ROI (if we had traded at the ask prices)
- Streak tracking (current W/L streak)

### 4. `tests/test_outcome_settlement.py`
- Test resolve_prediction for all 4 cases (BUY_YES+yes, BUY_YES+no, BUY_NO+yes, BUY_NO+no)
- Test sanity checks trigger on duplicate market_tickers
- Test with mock Kalshi API responses
- Test batch reconciliation with mix of settled/unsettled

### 5. `tests/test_daily_stats.py`
- Test stats computation on known data (5 wins, 3 losses → 62.5% win rate)
- Test calibration bucketing
- Test ROI calculation

## Reference Files (included for context)
- `outcome_tracker.py` — the BROKEN current tracker (see what's wrong)
- `kalshi_client.py` — how to call Kalshi API
- `predictions_log.py` — how predictions are currently logged
- `config.py` — current config

## Kalshi API Reference
- Get market: GET https://api.elections.kalshi.com/trade-api/v2/markets/{market_ticker}
- Response includes: `status` ("open"/"closed"/"settled") and `result` ("yes"/"no") when settled
- No authentication needed for public market data

## Success Criteria
- Settles predictions by polling Kalshi market endpoints until status=settled
- Eliminates dependence on ESPN scoreboards for outcomes
- Correctly resolves BUY_YES and BUY_NO predictions against yes/no results
- Sanity checks catch the "501 duplicate Bucks" type bugs
- Stats computation is correct and tested

## Important
- Create files in `outcomes/` directory
- Include `outcomes/__init__.py`
- The settlement checker should batch API calls (don't call per-prediction, call per-market_ticker)
- Rate limit Kalshi calls: max 10 requests/second
- Keep prediction format compatible with existing predictions.json structure (add fields, don't restructure)
