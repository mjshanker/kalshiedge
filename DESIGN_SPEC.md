# Kalshi Edge System Redesign Spec
# Source: GPT-5.2 Pro (extended thinking) — Feb 5, 2026
# Prompt: kalshi-gpt-pro-prompt.md + nba_model.py + matcher.py + outcome_tracker.py

## 1) Recommended Approach: C (Hybrid)

Phase 1 (fastest path to +EV): B for sports pregame — treat sportsbook consensus as "truth," alert when Kalshi diverges enough to overcome spread + fee.
Phase 2 (adds real in-play edge): C for in-play — use sportsbook pregame probability as prior, update with score + time.

## 2) Model Specification

### 2.1 Core Objects
- Market: market_ticker, event_ticker, yes_bid/ask, no_bid/ask, volume, open_interest, close_time, status, result
- Event identity: sport, home_name, away_name, start_time_utc
- Reference odds: p0_home (consensus vig-free home win prob), p0_uncertainty
- Live state: score_diff, seconds_remaining, possession

### 2.2 Reference Probability (Sportsbook Consensus)

Step 1 — American odds to implied probability:
  p_imp(A) = -A/(-A+100) if A < 0
  p_imp(A) = 100/(A+100) if A > 0

Step 2 — Remove vig (2-way):
  p_H = p_imp_H / (p_imp_H + p_imp_A)

Step 3 — Aggregate across books in logit space:
  logit(p) = ln(p/(1-p))
  ℓ₀ = median_b(logit(p_H^(b)))
  p₀_H = σ(ℓ₀) = 1/(1+e^(-ℓ₀))
  
Uncertainty (MAD → SD):
  s_ℓ = 1.4826 · median_b |logit(p_H^(b)) - ℓ₀|

### 2.3 In-Play Update Model (Hybrid C)

At 0-0 with full time remaining, model exactly recovers p₀_H.

Variables:
  d = score differential (home − away)
  τ = seconds remaining, T = regulation seconds (NBA 2880, NFL 3600)
  r = clip(τ/T, r_min, 1)

Time-scaled uncertainty:
  σ(τ) = σ_full·√r + σ_floor
  
Starting values:
  NBA: σ_full=11.5, σ_floor=0.35
  NFL: σ_full=13.5, σ_floor=0.35

Optional possession adjustment:
  d' = d + κ_pos · 1(home has possession)
  NBA κ_pos ≈ 0.8

Standardized evidence:
  z = d'/σ(τ)

Anchored logit update:
  ℓ_t = ℓ₀ + β·z
  p_H_raw(t) = σ(ℓ_t)
  β starts at 1.0, fitted per sport

### 2.4 Calibration (Platt Scaling)
  p_H_cal = σ(a + b·logit(p_H_raw))
  Fit a,b per sport (optionally per time bucket)
  Objective: minimize log loss on held-out games

### 2.5 Kalshi Execution Pricing
  y_a = 1 - n_b  (YES ask from NO bid)
  n_a = 1 - y_b  (NO ask from YES bid)

### 2.6 Fee Model (NOT "~1.5%")
  fee_total = ceil(0.07 · C · P · (1-P)) to $0.01
  Per-contract: fee(1,P) = ceil(0.07 · P · (1-P)) to $0.01
  Maker: coefficient 0.0175

### 2.7 EV and Edge
  EV_YES = p_H_cal - y_a - fee(1, y_a)
  EV_NO = (1 - p_H_cal) - n_a - fee(1, n_a)
  Alert if max(EV_YES, EV_NO) ≥ θ_$ (start at $0.02-0.03)

### 2.8 Confidence (Lower-Bound EV)
  ℓ_t_lower = ℓ_t - z_α·s_ℓ  (z_α=1.28 for 90%, 1.64 for 95%)
  p_lower = σ(ℓ_t_lower)
  EV_YES_lower = p_lower - y_a - fee(1, y_a)
  Alert only if lower-bound EV > 0

### 2.9 Kelly Sizing (Advisory Only)
  f*_YES = (p_H_cal - P_eff) / (1 - P_eff)
  f = k · max(0, f*)  with k=0.10 to 0.25
  C = floor(B · min(f, f_max) / P_eff)
  SIZE IS ADVISORY — never blocks alerts

## 3) Data Sources

### Kalshi (public, no API key needed)
  Base: https://api.elections.kalshi.com/trade-api/v2
  Markets: GET /markets?status=open&series_ticker=KXHIGHNY
  Event: GET /events/{event_ticker}
  Orderbook: GET /markets/{market_ticker}/orderbook

### Sports Odds (reference market)
  Primary: The Odds API v4 — https://api.the-odds-api.com/v4/
  Fallback: odds-api.io (free tier, 100 req/hr)
  Start with moneyline (h2h) for NBA/NFL/CBB

### Live Game State
  ESPN scoreboard endpoints (existing) — good enough for Phase 2

## 4) Matcher Fix Strategy

### Key shift: match via Kalshi yes_sub_title / no_sub_title, not title hacks

### Two-stage resolver:
  Stage A — hard filters: time window (|t_kalshi_close - t_odds_start| ≤ 6h), home/away orientation
  Stage B — fuzzy match: token-based similarity on normalized strings, threshold ≥ 0.90, gap to 2nd best ≥ 0.05
  
### Persist mappings in SQLite (don't re-solve every poll)
### UFC/tennis: normalize "Last, First", suffixes, token-set similarity with stricter thresholds
### Fix "NBA only matches LIVE games": join Kalshi markets with odds API schedule, not ESPN live feed

## 5) Simplified Alert Pipeline (7 gates, not 10)

1. Data integrity & matching (confident mapping exists)
2. Execution price reconstruction (correct asks + fees)
3. EV computation (pick best side)
4. Liquidity filter (spread ≤ 6¢, min volume)
5. Model health gate (sport-level; disable if rolling performance bad)
6. Alert policy (cooldown 120s per market+side, hysteresis Δ+1¢)
7. Sizer as advisory output (NEVER blocks alerts)

REMOVED: modelability score, confidence 40/100, regime pause, edge persistence, paper trading simulator

## 6) Backtesting Framework

### Storage: SQLite event-sourced snapshots per poll cycle
### Outcomes: settle via Kalshi API result (not ESPN)
### Fill model: taker at ask, hold to settlement, pay fee
### Metrics: log loss, Brier score, realized ROI, calibration curve
### Minimum N: 300+ for model comparison, 500+ settled alerts for ROI confidence

## 7) Work Streams (6 parallel, for Codex agent swarms)

### WS1 — Kalshi Pricing + Fee Engine (FOUNDATION)
  Files: kalshi_edge/pricing/kalshi_quotes.py, kalshi_fees.py, tests/
  Success: unit tests reproduce fee schedule, ask reconstruction correct
  Dependencies: NONE

### WS2 — Sportsbook Odds Ingestion + Consensus
  Files: kalshi_edge/benchmarks/odds_provider.py, theoddsapi_client.py, odds_consensus.py, tests/
  Success: vig removal + median-logit consensus produces p0_home and s_logit
  Dependencies: NONE

### WS3 — Anchored In-Play Model v2
  Files: kalshi_edge/models/anchored_inplay.py, nba_anchored.py, nfl_anchored.py, calibration/platt.py, tests/
  Success: at score_diff=0, seconds=T → p_inplay == p0 (±1e-6); monotonicity; saturation
  Dependencies: WS2 (can mock p0)

### WS4 — Matcher v2
  Files: kalshi_edge/matching/normalize.py, matcher_v2.py, mapping_store.py (SQLite), tests/
  Success: NBA match rate >95%, UFC >80%, no giant alias dicts
  Dependencies: WS2 odds event format (can mock)

### WS5 — Backtesting + Storage
  Files: kalshi_edge/storage/snapshots_db.py, backtest/replay.py, metrics.py, report.py, tests/
  Success: ingest predictions.json, produce report, deterministic replay
  Dependencies: WS1 (fee model)

### WS6 — Outcome Tracker v2
  Files: kalshi_edge/outcomes/kalshi_settlement_tracker.py, reconcile.py, tests/
  Success: settle via Kalshi API, flag duplicate predictions, sport-independent
  Dependencies: Kalshi client (existing)

## 8) Priority Order

FIRST (blocks fake alerts):
  1. WS1 (fees + quotes)
  2. WS2 (odds consensus) 
  3. WS4 (matcher v2)

IN PARALLEL:
  4. WS6 (settlement tracker)
  5. WS5 (backtesting)

THEN:
  6. WS3 (anchored in-play model)

## 9) Risk Assessment

1. Matching mistakes (HIGHEST) — wrong event = nonsense edges. Detect with confidence scores + manual sampling.
2. Settlement rule mismatch — OT handling differs between sportsbooks and Kalshi. Use Kalshi result directly.
3. Odds feed quality — cache + degrade gracefully if stale.
4. In-play latency — Phase 1 is pregame only (less latency-sensitive).
5. Overfitting calibration — start conservative, require minimum N per bucket.

## API Endpoints Cheat Sheet

Kalshi: https://api.elections.kalshi.com/trade-api/v2
  GET /markets?status=open&series_ticker=...
  GET /events/{event_ticker}
  GET /markets/{market_ticker}
  GET /markets/{market_ticker}/orderbook

The Odds API v4:
  https://api.the-odds-api.com/v4/sports/?apiKey=KEY
  https://api.the-odds-api.com/v4/sports/{sport_key}/odds?regions=us&oddsFormat=american&apiKey=KEY

odds-api.io:
  https://api.odds-api.io/v3/events?apiKey=KEY&sport=football
