"""Pre-game win probability models using team ratings."""

import asyncio
import logging
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)

# ESPN team stats endpoints
ESPN_STANDINGS = {
    "nba": "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings",
    "nfl": "https://site.api.espn.com/apis/v2/sports/football/nfl/standings",
}

# Cache for team ratings
_team_ratings_cache = {}
_cache_time = None


async def fetch_nba_team_ratings() -> dict[str, float]:
    """Fetch NBA team ratings based on win percentage and point differential.
    
    Returns dict mapping team name -> rating (0-1 scale, 0.5 = average)
    """
    url = "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings"
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status != 200:
                    logger.warning(f"ESPN standings returned {response.status}")
                    return {}
                
                data = await response.json()
                return _parse_nba_standings(data)
    except Exception as e:
        logger.warning(f"Failed to fetch NBA standings: {e}")
        return {}


def _parse_nba_standings(data: dict) -> dict[str, float]:
    """Parse ESPN standings into team ratings."""
    ratings = {}
    
    # Navigate to conference children
    for conf in data.get("children", []):
        standings = conf.get("standings", {})
        entries = standings.get("entries", [])
        
        for entry in entries:
            team_data = entry.get("team", {})
            team_name = team_data.get("shortDisplayName", "")
            team_abbr = team_data.get("abbreviation", "")
            display_name = team_data.get("displayName", "")
            
            # Get stats as dict
            stats = {}
            for s in entry.get("stats", []):
                name = s.get("name", s.get("abbreviation", ""))
                val = s.get("value", 0)
                stats[name] = val
            
            # Get stats - ESPN uses these exact names
            wins = stats.get("wins", 0)
            losses = stats.get("losses", 0)
            win_pct = stats.get("winPercent", 0)
            avg_diff = stats.get("differential", 0)  # Per game differential
            
            games = wins + losses
            
            if games > 0:
                # Use provided win percentage (more accurate)
                if win_pct == 0:
                    win_pct = wins / games
                
                # Use per-game differential directly
                pt_diff = avg_diff
                
                # Combined rating: 70% win%, 30% normalized pt diff
                pt_diff_norm = (pt_diff + 15) / 30
                pt_diff_norm = max(0, min(1, pt_diff_norm))
                
                rating = 0.7 * win_pct + 0.3 * pt_diff_norm
                
                # Store by multiple keys for matching
                if team_name:
                    ratings[team_name.lower()] = rating
                if team_abbr:
                    ratings[team_abbr.lower()] = rating
                if display_name:
                    ratings[display_name.lower()] = rating
                    # Also store just the team part (e.g., "Celtics" from "Boston Celtics")
                    parts = display_name.split()
                    if len(parts) > 1:
                        ratings[parts[-1].lower()] = rating
    
    return ratings


async def fetch_soccer_team_ratings(league: str = "epl") -> dict[str, float]:
    """Fetch soccer team ratings from standings."""
    
    league_urls = {
        "epl": "https://site.api.espn.com/apis/v2/sports/soccer/eng.1/standings",
        "laliga": "https://site.api.espn.com/apis/v2/sports/soccer/esp.1/standings",
    }
    
    url = league_urls.get(league)
    if not url:
        return {}
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status != 200:
                    return {}
                
                data = await response.json()
                return _parse_soccer_standings(data)
    except Exception as e:
        logger.warning(f"Failed to fetch soccer standings: {e}")
        return {}


def _parse_soccer_standings(data: dict) -> dict[str, float]:
    """Parse soccer standings into ratings."""
    ratings = {}
    
    for child in data.get("children", []):
        for entry in child.get("standings", {}).get("entries", []):
            team = entry.get("team", {})
            name = team.get("shortDisplayName", "")
            abbr = team.get("abbreviation", "")
            
            stats = {s["name"]: s["value"] for s in entry.get("stats", [])}
            
            # Points per game is a good rating metric
            points = stats.get("points", 0)
            games = stats.get("gamesPlayed", 0)
            
            if games > 0:
                ppg = points / games  # Max 3 per game
                rating = ppg / 3.0  # Normalize to 0-1
                
                ratings[name.lower()] = rating
                if abbr:
                    ratings[abbr.lower()] = rating
    
    return ratings


def calculate_pregame_win_prob(
    home_rating: float,
    away_rating: float,
    home_advantage: float = 0.03,  # ~3% home court advantage
) -> dict[str, float]:
    """Calculate pre-game win probability from ratings.
    
    Uses log5 method for converting ratings to head-to-head probability.
    
    Args:
        home_rating: Home team rating (0-1)
        away_rating: Away team rating (0-1)
        home_advantage: Home court/field advantage boost
    
    Returns:
        Dict with home_win and away_win probabilities
    """
    # Adjust for home advantage
    adj_home = min(0.95, home_rating + home_advantage)
    adj_away = away_rating
    
    # Log5 formula
    # P(A beats B) = (pA - pA*pB) / (pA + pB - 2*pA*pB)
    numerator = adj_home - (adj_home * adj_away)
    denominator = adj_home + adj_away - (2 * adj_home * adj_away)
    
    if denominator <= 0:
        home_prob = 0.5
    else:
        home_prob = numerator / denominator
    
    # Clamp to reasonable range
    home_prob = max(0.05, min(0.95, home_prob))
    
    return {
        "home_win": home_prob,
        "away_win": 1 - home_prob,
    }


def get_team_rating(ratings: dict, team_name: str) -> Optional[float]:
    """Look up team rating with fuzzy matching."""
    # Direct match
    key = team_name.lower()
    if key in ratings:
        return ratings[key]
    
    # Try partial match
    for k, v in ratings.items():
        if key in k or k in key:
            return v
    
    # Try abbreviation-like matching (first letters)
    for k, v in ratings.items():
        if len(key) <= 4 and k.startswith(key):
            return v
    
    return None


# Team name aliases for matching
TEAM_ALIASES = {
    # NBA
    "los angeles l": ["lakers", "lal", "la lakers"],
    "los angeles c": ["clippers", "lac", "la clippers"],
    "golden state": ["warriors", "gsw"],
    "oklahoma city": ["thunder", "okc"],
    "san antonio": ["spurs", "sas"],
    "new york": ["knicks", "nyk"],
    "brooklyn": ["nets", "bkn"],
    "new orleans": ["pelicans", "nop"],
    "minnesota": ["timberwolves", "min", "wolves"],
    "portland": ["trail blazers", "por", "blazers"],
    # Soccer
    "man city": ["manchester city", "mcfc"],
    "man united": ["manchester united", "mufc"],
    "spurs": ["tottenham"],
}


def normalize_team_name(name: str) -> str:
    """Normalize team name for matching."""
    name = name.lower().strip()
    
    # Check aliases
    for canonical, aliases in TEAM_ALIASES.items():
        if name in aliases or name == canonical:
            return canonical
        for alias in aliases:
            if alias in name:
                return canonical
    
    return name
