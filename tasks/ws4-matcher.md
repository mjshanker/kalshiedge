# Work Stream 4: Matcher v2 (Kalshi ↔ Odds Events, Sport-Agnostic)

## Goal
Replace the brittle team-name-alias-based matcher with a robust two-stage resolver that achieves >95% NBA match rate and >80% UFC match rate without giant hand-maintained dictionaries.

## The Current Problem
The current matcher uses large alias dictionaries and fragile title parsing (e.g., splitting "Cleveland at Portland Winner?"). Results: NBA sometimes matches during live games, but UFC (468 games, 864 markets) matches ZERO. Soccer doesn't even appear.

## Key Design Shift
Match via Kalshi market metadata (yes_sub_title, no_sub_title) + time proximity, NOT title string hacking. Also: match against odds API events (from Work Stream 2), not just ESPN live games. This means we can match pregame markets too.

## What To Build

### 1. `matching/normalize.py`
String normalization utilities:
- Lowercase, remove punctuation/diacritics, collapse whitespace
- Strip common suffixes: "win", "beat", "defeat", "to win", "winner"
- Handle "Last, First" → "First Last" for fighters
- Handle suffixes: Jr., III, Sr.
- Remove apostrophes, hyphens → spaces
- Unicode normalization (NFD → strip combining chars)

### 2. `matching/matcher_v2.py`
Two-stage matching:

**Stage A — Hard filters (cheap, high precision):**
- Time window: |t_kalshi_close - t_event_start| ≤ 6 hours
- Sport must match (NBA market → NBA game)

**Stage B — Fuzzy match scoring (high recall):**
- Token-based similarity on normalized team/player names
- Score = similarity(home) + similarity(away) + time_proximity_score
- Choose best candidate if: score ≥ 0.90 AND gap to second-best ≥ 0.05
- For UFC/tennis: match fighter names with stricter thresholds

Input types:
```python
@dataclass
class KalshiMarket:
    market_ticker: str
    event_ticker: str
    title: str
    yes_sub_title: str  # e.g., "Celtics" or "Celtics win"
    no_sub_title: str
    close_time: str     # ISO-8601
    sport: str          # inferred from series_ticker prefix

@dataclass  
class OddsEvent:
    event_id: str
    sport: str
    home_team: str
    away_team: str
    commence_time: str  # ISO-8601

@dataclass
class MatchResult:
    kalshi_market: KalshiMarket
    odds_event: OddsEvent
    match_score: float
    match_method: str   # "exact", "fuzzy", "sub_title"
```

### 3. `matching/mapping_store.py`
SQLite-based persistent mapping cache:
- Store resolved (kalshi_event_ticker → odds_event_id, home, away)
- Store (kalshi_team_string → canonical_team_id)
- Lookup before re-solving each poll cycle
- Invalidate stale mappings (>24h old)

### 4. `tests/test_matcher_v2.py`
Fixture-based tests:
- NBA: "Celtics at Heat Winner?" + yes_sub_title="Celtics" → matches Boston Celtics vs Miami Heat
- NBA: various title formats from actual Kalshi markets
- UFC: fighter name matching with different name formats
- Time window filtering (reject games >6h apart)
- Ambiguous matches (two games same day, different times) — should pick closest
- No-match scenarios (return None, don't force a bad match)

### 5. `tests/test_normalize.py`
- "Los Angeles Lakers" → "los angeles lakers"
- "O'Brien Jr." → "obrien jr"
- "Oliveira, Charles" → "charles oliveira"
- Diacritics: "José" → "jose"
- "Celtics win" → "celtics" (after suffix strip)

## Reference Files (included for context)
- `matcher.py` — current broken matcher (see the alias dictionaries and parsing logic)
- `market_matcher.py` — another matching attempt
- `kalshi_client.py` — how Kalshi markets are fetched (note available fields)
- `espn_client.py` — ESPN client (for reference, but matcher should work with odds API events too)
- `ufc_client.py` — UFC data source

## Success Criteria
- On fixture datasets: NBA match rate >95%, UFC match rate >80%
- Does NOT rely on manual alias dictionaries (small last-mile patches OK)
- SQLite cache prevents redundant re-matching
- Handles all sports uniformly through the same interface
- Graceful degradation: returns None for uncertain matches, never forces a bad match

## Important
- Create files in `matching/` directory
- Include `matching/__init__.py`
- The matcher takes lists of KalshiMarkets and OddsEvents, returns list of MatchResults
- Pure matching logic — no API calls in the matcher itself
- The SQLite store is the only stateful component
