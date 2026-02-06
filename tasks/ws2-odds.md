# Work Stream 2: Sportsbook Odds Ingestion + Consensus Probability

## Goal
Produce a stable, vig-free consensus home-win probability (p0_home) from real sportsbook odds for NBA, NFL, and CBB. This replaces the current system's fatal flaw of having no team-strength awareness.

## Context
The current system's NBA model gives ~52-55% to every home team regardless of who's playing. It doesn't know if it's the Celtics or the Wizards. This work stream fixes that by importing real odds from sportsbooks.

## Data Source
The Odds API v4 (we have an API key):
- Base: https://api.the-odds-api.com
- Sports: GET /v4/sports/?apiKey={apiKey}
- Odds: GET /v4/sports/{sport_key}/odds/?apiKey={apiKey}&regions=us&oddsFormat=american&markets=h2h

Sport keys: basketball_nba, americanfootball_nfl, basketball_ncaab

API key will be provided via environment variable ODDS_API_KEY.

Free tier: 500 credits/month. Each odds request = 1 credit per sport+region. Cache aggressively.

## What To Build

### 1. `benchmarks/odds_provider.py`
Abstract interface for odds providers:
```python
class OddsProvider(ABC):
    def get_upcoming_odds(self, sport: str) -> list[GameOdds]: ...

@dataclass
class BookmakerOdds:
    bookmaker: str
    home_price: int  # American odds
    away_price: int  # American odds
    last_update: str

@dataclass
class GameOdds:
    event_id: str
    sport: str
    home_team: str
    away_team: str
    commence_time: str  # ISO-8601
    bookmakers: list[BookmakerOdds]
```

### 2. `benchmarks/theoddsapi_client.py`
Implementation using The Odds API v4:
- Fetch odds for a sport
- Cache responses for configurable TTL (default 5 minutes)
- Track remaining API credits (from response headers: x-requests-remaining)
- Graceful degradation when rate limited
- Map sport names to API sport keys

### 3. `benchmarks/odds_consensus.py`
Convert raw American odds to consensus probability:

Step 1 — American odds to implied probability:
```
p_imp(A) = -A/(-A+100)  if A < 0
p_imp(A) = 100/(A+100)  if A > 0
```

Step 2 — Remove vig (2-way):
```
p_H = p_imp_H / (p_imp_H + p_imp_A)
```

Step 3 — Aggregate across books using median in logit space:
```
logit(p) = ln(p/(1-p))
ℓ₀ = median_b(logit(p_H^(b)))
p₀_H = 1/(1+e^(-ℓ₀))
```

Uncertainty estimate (MAD → SD):
```
s_ℓ = 1.4826 × median_b |logit(p_H^(b)) - ℓ₀|
```

Output per game:
```python
@dataclass
class ConsensusOdds:
    home_team: str
    away_team: str
    commence_time: str
    p0_home: float        # vig-free consensus probability
    s_logit: float        # uncertainty (logit-space std dev)
    n_bookmakers: int     # how many books contributed
    raw_odds: list[BookmakerOdds]
```

### 4. `tests/test_odds_conversion.py`
- Test American odds → implied probability (positive and negative odds)
- Test vig removal on known examples
- Test median-logit aggregation with 3+ bookmakers
- Test edge cases: only 1 bookmaker, extreme odds (-5000/+2000)
- Test uncertainty calculation

### 5. `tests/test_theoddsapi_client.py`
- Mock HTTP responses matching The Odds API v4 format
- Test caching behavior
- Test credit tracking

## Reference Files (included for context)
- `pregame_model.py` — current pregame logic (uses ESPN BPI, not sportsbook odds — REPLACE approach)
- `espn_client.py` — current ESPN client (keep for live game data, but don't use for probabilities)
- `config.py` — current config

## Success Criteria
- Given sample American odds inputs, tests validate implied prob conversion + vig removal + aggregation
- Produces p0_home and s_logit for at least NBA
- Caching prevents excessive API calls (stays within 500/month budget)
- All functions are pure math (except the HTTP client)

## Important
- Create new files in `benchmarks/` directory
- Include `benchmarks/__init__.py`
- The HTTP client should be the ONLY file that makes network calls
- Everything else is pure math with unit tests
- Type hints and docstrings on all functions
