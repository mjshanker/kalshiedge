# Work Stream 3: Anchored In-Play Model v2 (NBA + NFL)

## Goal
Replace the broken NBA/NFL win probability models with anchored models that use a real pregame probability as a prior. The current NBA model gives ~52-55% to every home team at tip-off — catastrophically wrong. The new model MUST exactly recover the pregame probability at game start.

## The Core Problem (included for context)
Current model at Bucks vs Celtics, Q1 0-0: outputs 54% Celtics. Market says 85%. Model says "buy Bucks." Celtics are the best team in the league. This is because the model has NO team strength input — just score differential + time.

## What To Build

### 1. `models/anchored_inplay.py` (shared math)
The anchored logit update model:

```python
def anchored_win_probability(
    p0_home: float,         # pregame consensus probability (from sportsbook odds)
    score_diff: float,      # home_score - away_score
    seconds_remaining: float,
    total_seconds: float,   # regulation length (NBA=2880, NFL=3600)
    sigma_full: float,      # sport-specific (NBA=11.5, NFL=13.5)
    sigma_floor: float = 0.35,
    beta: float = 1.0,      # evidence weight (fit later)
    possession_home: bool = False,
    kappa_pos: float = 0.0  # possession adjustment (NBA=0.8, NFL=0)
) -> float:
```

Math:
```
ℓ₀ = logit(p0_home)                           # pregame prior in logit space
r = clip(seconds_remaining / total_seconds, r_min, 1.0)
σ(τ) = σ_full × √r + σ_floor                  # time-scaled uncertainty
d' = score_diff + κ_pos × 1(possession_home)   # adjusted differential
z = d' / σ(τ)                                  # standardized evidence
ℓ_t = ℓ₀ + β × z                              # anchored logit update
p_raw = 1 / (1 + e^(-ℓ_t))                     # raw probability
```

KEY INVARIANT: When score_diff=0, seconds_remaining=total_seconds, and no possession:
  z = 0, so ℓ_t = ℓ₀, so p_raw = p0_home EXACTLY.

### 2. `models/calibration/platt.py`
Platt scaling for post-hoc calibration:
```
p_cal = σ(a + b × logit(p_raw))
```
- Fit a, b per sport using log loss minimization
- Optionally fit per time bucket: r ∈ (0.7,1], (0.3,0.7], (0,0.3]
- Start with a=0, b=1 (identity) until enough data to calibrate
- Function to fit from historical data: fit_platt(predictions, outcomes) → (a, b)

### 3. `models/nba_anchored.py`
NBA-specific wrapper:
```python
NBA_REGULATION_SECONDS = 2880
NBA_SIGMA_FULL = 11.5
NBA_SIGMA_FLOOR = 0.35
NBA_KAPPA_POS = 0.8
NBA_BETA = 1.0

def nba_win_probability(p0_home, score_diff, seconds_remaining, possession_home=False):
    return anchored_win_probability(
        p0_home, score_diff, seconds_remaining,
        NBA_REGULATION_SECONDS, NBA_SIGMA_FULL, NBA_SIGMA_FLOOR,
        NBA_BETA, possession_home, NBA_KAPPA_POS
    )
```

### 4. `models/nfl_anchored.py`
Same pattern for NFL:
- NFL_REGULATION_SECONDS = 3600
- NFL_SIGMA_FULL = 13.5
- NFL_SIGMA_FLOOR = 0.35
- NFL_KAPPA_POS = 0.0 (don't adjust for possession in NFL)

### 5. `tests/test_anchored_model_invariants.py`
Critical tests:
- **Anchor test:** At score_diff=0, seconds=T → p_inplay == p0 (within 1e-6) for ANY p0
- **Monotonicity:** Increasing score_diff increases p for home team
- **Saturation:** As seconds_remaining→0 with large score_diff, probability approaches 0 or 1
- **Symmetry:** p(home, +d) = 1 - p(home, -d) when p0=0.5
- **Bounds:** Output always in (0, 1)
- **Various p0 values:** Test with p0=0.20, 0.50, 0.65, 0.85, 0.95
- **Regression test:** Celtics (p0=0.85) vs Bucks at 0-0 must return ~0.85, NOT 0.54

### 6. `tests/test_platt_calibration.py`
- Identity calibration (a=0, b=1) returns input unchanged
- Fitting on synthetic perfectly-calibrated data returns ~identity
- Fitting on biased data shifts appropriately

## Reference Files (included for context)
- `nba_model.py` — the BROKEN current model (see what NOT to do)
- `nfl_model.py` — current NFL model (same problems)
- `pregame_model.py` — current pregame approach (uses ESPN BPI — we're replacing with sportsbook odds)
- `config.py` — current config

## Success Criteria
- ALL invariant tests pass
- The Celtics regression test proves the fatal bug is fixed
- Model is a drop-in replacement (same function signature pattern)
- Platt calibration is ready to use once historical data is available

## Important
- Create files in `models/` and `models/calibration/` directories
- The model should accept p0_home as input (it comes from Work Stream 2)
- For testing, mock p0_home with realistic values (0.3 to 0.9)
- Do NOT hardcode team names or ratings — all team strength comes via p0_home
- Pure math, no API calls, no side effects
