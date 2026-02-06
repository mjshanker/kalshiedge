# Work Stream 1: Kalshi Pricing + Fee Engine

## Goal
Build the canonical "execution price + fee" math module. This is the FOUNDATION that all other work streams depend on.

## Context
This is part of a complete redesign of a Kalshi prediction market edge detection system. The current system has a flat ~1.5% fee assumption which is wrong. Kalshi's actual fee structure is more complex.

## What To Build

### 1. `pricing/kalshi_quotes.py`
Bid/ask reconstruction from Kalshi's bids-only orderbook:
- YES ask = 1 - NO bid (in dollars)
- NO ask = 1 - YES bid (in dollars)
- Handle missing/empty orderbook gracefully
- Normalize cents ↔ dollars consistently
- Compute mid, spread

### 2. `pricing/kalshi_fees.py`
Kalshi's actual fee formula:
```
fee_total = ceil(0.07 × C × P × (1-P))  rounded up to $0.01
```
Where C = contracts, P = price in dollars.

Per-contract fee:
```
fee(1, P) = ceil(0.07 × P × (1-P))  rounded up to $0.01
```

Maker fee uses coefficient 0.0175 instead of 0.07.

### 3. `pricing/execution.py`
Compute effective entry cost and expected value:
```
P_eff_YES = y_a + fee(1, y_a)     # total cost to buy YES
P_eff_NO = n_a + fee(1, n_a)      # total cost to buy NO

EV_YES = p_model - y_a - fee(1, y_a)
EV_NO = (1 - p_model) - n_a - fee(1, n_a)
```

Pick the side with larger EV. Alert threshold: EV ≥ $0.02-0.03.

### 4. `tests/test_kalshi_fees.py`
Unit tests that:
- Reproduce multiple rows from Kalshi's fee schedule
- Test edge cases: P=0.01, P=0.50, P=0.99
- Test rounding (always rounds UP to next cent)
- Test maker vs taker fees

### 5. `tests/test_kalshi_spread_reconstruction.py`
Unit tests that:
- Given YES bid and NO bid, correctly reconstruct asks
- Handle missing bids (return None/NaN, not crash)
- Verify spread calculation

## Reference Files (included for context)
- `kalshi_client.py` — current Kalshi API client (read for understanding API structure)
- `fee_calculator.py` — current fee logic (REPLACE with correct formula)
- `fee_model.py` — current fee model (REPLACE)
- `edge_calculator.py` — current edge calculation (REPLACE EV math)
- `config.py` — current config (note the wrong KALSHI_FEE = 0.015)

## Success Criteria
- All unit tests pass
- Fee calculations match Kalshi's documented formula exactly
- Ask reconstruction matches Kalshi's documented reciprocal relationship
- EV computation accounts for actual fees, not a flat percentage

## Important
- Create new files in a `pricing/` directory (don't modify originals — we'll integrate later)
- Include `pricing/__init__.py`
- All functions should be pure (no side effects, no API calls) — just math
- Type hints on all functions
- Docstrings with formulas
