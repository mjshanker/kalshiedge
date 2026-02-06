"""Match ESPN live games with Kalshi markets."""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Team name aliases for normalization
# Maps various forms -> canonical name
NBA_TEAM_ALIASES = {
    # Lakers
    "lakers": "Lakers",
    "la lakers": "Lakers",
    "los angeles lakers": "Lakers",
    "los angeles l": "Lakers",
    "lal": "Lakers",
    
    # Clippers
    "clippers": "Clippers",
    "la clippers": "Clippers", 
    "los angeles clippers": "Clippers",
    "los angeles c": "Clippers",
    "lac": "Clippers",
    
    # Celtics
    "celtics": "Celtics",
    "boston celtics": "Celtics",
    "boston": "Celtics",
    "bos": "Celtics",
    
    # Heat
    "heat": "Heat",
    "miami heat": "Heat",
    "miami": "Heat",
    "mia": "Heat",
    
    # Bucks
    "bucks": "Bucks",
    "milwaukee bucks": "Bucks",
    "milwaukee": "Bucks",
    "mil": "Bucks",
    
    # Bulls
    "bulls": "Bulls",
    "chicago bulls": "Bulls",
    "chicago": "Bulls",
    "chi": "Bulls",
    
    # Cavaliers
    "cavaliers": "Cavaliers",
    "cavs": "Cavaliers",
    "cleveland cavaliers": "Cavaliers",
    "cleveland": "Cavaliers",
    "cle": "Cavaliers",
    
    # Warriors
    "warriors": "Warriors",
    "golden state warriors": "Warriors",
    "golden state": "Warriors",
    "gsw": "Warriors",
    
    # Nets
    "nets": "Nets",
    "brooklyn nets": "Nets",
    "brooklyn": "Nets",
    "bkn": "Nets",
    
    # Knicks
    "knicks": "Knicks",
    "new york knicks": "Knicks",
    "new york": "Knicks",
    "nyk": "Knicks",
    
    # 76ers
    "76ers": "76ers",
    "sixers": "76ers",
    "philadelphia 76ers": "76ers",
    "philadelphia": "76ers",
    "phi": "76ers",
    
    # Raptors
    "raptors": "Raptors",
    "toronto raptors": "Raptors",
    "toronto": "Raptors",
    "tor": "Raptors",
    
    # Pacers
    "pacers": "Pacers",
    "indiana pacers": "Pacers",
    "indiana": "Pacers",
    "ind": "Pacers",
    
    # Hawks
    "hawks": "Hawks",
    "atlanta hawks": "Hawks",
    "atlanta": "Hawks",
    "atl": "Hawks",
    
    # Hornets
    "hornets": "Hornets",
    "charlotte hornets": "Hornets",
    "charlotte": "Hornets",
    "cha": "Hornets",
    
    # Wizards
    "wizards": "Wizards",
    "washington wizards": "Wizards",
    "washington": "Wizards",
    "was": "Wizards",
    
    # Magic
    "magic": "Magic",
    "orlando magic": "Magic",
    "orlando": "Magic",
    "orl": "Magic",
    
    # Pistons
    "pistons": "Pistons",
    "detroit pistons": "Pistons",
    "detroit": "Pistons",
    "det": "Pistons",
    
    # Spurs
    "spurs": "Spurs",
    "san antonio spurs": "Spurs",
    "san antonio": "Spurs",
    "sa": "Spurs",
    
    # Rockets
    "rockets": "Rockets",
    "houston rockets": "Rockets",
    "houston": "Rockets",
    "hou": "Rockets",
    
    # Mavericks
    "mavericks": "Mavericks",
    "mavs": "Mavericks",
    "dallas mavericks": "Mavericks",
    "dallas": "Mavericks",
    "dal": "Mavericks",
    
    # Pelicans
    "pelicans": "Pelicans",
    "new orleans pelicans": "Pelicans",
    "new orleans": "Pelicans",
    "no": "Pelicans",
    "nop": "Pelicans",
    
    # Grizzlies
    "grizzlies": "Grizzlies",
    "memphis grizzlies": "Grizzlies",
    "memphis": "Grizzlies",
    "mem": "Grizzlies",
    
    # Timberwolves
    "timberwolves": "Timberwolves",
    "wolves": "Timberwolves",
    "minnesota timberwolves": "Timberwolves",
    "minnesota": "Timberwolves",
    "min": "Timberwolves",
    
    # Thunder
    "thunder": "Thunder",
    "oklahoma city thunder": "Thunder",
    "oklahoma city": "Thunder",
    "okc": "Thunder",
    
    # Nuggets
    "nuggets": "Nuggets",
    "denver nuggets": "Nuggets",
    "denver": "Nuggets",
    "den": "Nuggets",
    
    # Trail Blazers
    "trail blazers": "Trail Blazers",
    "blazers": "Trail Blazers",
    "portland trail blazers": "Trail Blazers",
    "portland": "Trail Blazers",
    "por": "Trail Blazers",
    
    # Jazz
    "jazz": "Jazz",
    "utah jazz": "Jazz",
    "utah": "Jazz",
    "uta": "Jazz",
    
    # Suns
    "suns": "Suns",
    "phoenix suns": "Suns",
    "phoenix": "Suns",
    "phx": "Suns",
    
    # Kings
    "kings": "Kings",
    "sacramento kings": "Kings",
    "sacramento": "Kings",
    "sac": "Kings",
}

NFL_TEAM_ALIASES = {
    # Chiefs
    "chiefs": "Chiefs",
    "kansas city chiefs": "Chiefs",
    "kansas city": "Chiefs",
    "kc": "Chiefs",
    
    # Eagles
    "eagles": "Eagles",
    "philadelphia eagles": "Eagles",
    "philly": "Eagles",
    "phi": "Eagles",
    
    # 49ers
    "49ers": "49ers",
    "niners": "49ers",
    "san francisco 49ers": "49ers",
    "san francisco": "49ers",
    "sf": "49ers",
    
    # Cowboys
    "cowboys": "Cowboys",
    "dallas cowboys": "Cowboys",
    "dallas": "Cowboys",
    "dal": "Cowboys",
    
    # Bills
    "bills": "Bills",
    "buffalo bills": "Bills",
    "buffalo": "Bills",
    "buf": "Bills",
    
    # Dolphins
    "dolphins": "Dolphins",
    "miami dolphins": "Dolphins",
    "miami": "Dolphins",
    "mia": "Dolphins",
    
    # Ravens
    "ravens": "Ravens",
    "baltimore ravens": "Ravens",
    "baltimore": "Ravens",
    "bal": "Ravens",
    
    # Lions
    "lions": "Lions",
    "detroit lions": "Lions",
    "detroit": "Lions",
    "det": "Lions",
    
    # Packers
    "packers": "Packers",
    "green bay packers": "Packers",
    "green bay": "Packers",
    "gb": "Packers",
    
    # Bengals
    "bengals": "Bengals",
    "cincinnati bengals": "Bengals",
    "cincinnati": "Bengals",
    "cin": "Bengals",
    
    # Seahawks
    "seahawks": "Seahawks",
    "seattle seahawks": "Seahawks",
    "seattle": "Seahawks",
    "sea": "Seahawks",
    
    # Commanders
    "commanders": "Commanders",
    "washington commanders": "Commanders",
    "washington": "Commanders",
    "was": "Commanders",
    
    # Vikings
    "vikings": "Vikings",
    "minnesota vikings": "Vikings",
    "minnesota": "Vikings",
    "min": "Vikings",
    
    # Broncos
    "broncos": "Broncos",
    "denver broncos": "Broncos",
    "denver": "Broncos",
    "den": "Broncos",
    
    # Jets
    "jets": "Jets",
    "new york jets": "Jets",
    "nyj": "Jets",
    
    # Giants
    "giants": "Giants",
    "new york giants": "Giants",
    "nyg": "Giants",
    
    # Raiders
    "raiders": "Raiders",
    "las vegas raiders": "Raiders",
    "las vegas": "Raiders",
    "lv": "Raiders",
    
    # Chargers
    "chargers": "Chargers",
    "los angeles chargers": "Chargers",
    "la chargers": "Chargers",
    "lac": "Chargers",
    
    # Rams
    "rams": "Rams",
    "los angeles rams": "Rams",
    "la rams": "Rams",
    "lar": "Rams",
    
    # Cardinals
    "cardinals": "Cardinals",
    "arizona cardinals": "Cardinals",
    "arizona": "Cardinals",
    "ari": "Cardinals",
    
    # Steelers
    "steelers": "Steelers",
    "pittsburgh steelers": "Steelers",
    "pittsburgh": "Steelers",
    "pit": "Steelers",
    
    # Browns
    "browns": "Browns",
    "cleveland browns": "Browns",
    "cleveland": "Browns",
    "cle": "Browns",
    
    # Titans
    "titans": "Titans",
    "tennessee titans": "Titans",
    "tennessee": "Titans",
    "ten": "Titans",
    
    # Colts
    "colts": "Colts",
    "indianapolis colts": "Colts",
    "indianapolis": "Colts",
    "ind": "Colts",
    
    # Jaguars
    "jaguars": "Jaguars",
    "jags": "Jaguars",
    "jacksonville jaguars": "Jaguars",
    "jacksonville": "Jaguars",
    "jax": "Jaguars",
    
    # Texans
    "texans": "Texans",
    "houston texans": "Texans",
    "houston": "Texans",
    "hou": "Texans",
    
    # Patriots
    "patriots": "Patriots",
    "pats": "Patriots",
    "new england patriots": "Patriots",
    "new england": "Patriots",
    "ne": "Patriots",
    
    # Saints
    "saints": "Saints",
    "new orleans saints": "Saints",
    "new orleans": "Saints",
    "no": "Saints",
    
    # Panthers
    "panthers": "Panthers",
    "carolina panthers": "Panthers",
    "carolina": "Panthers",
    "car": "Panthers",
    
    # Falcons
    "falcons": "Falcons",
    "atlanta falcons": "Falcons",
    "atlanta": "Falcons",
    "atl": "Falcons",
    
    # Buccaneers
    "buccaneers": "Buccaneers",
    "bucs": "Buccaneers",
    "tampa bay buccaneers": "Buccaneers",
    "tampa bay": "Buccaneers",
    "tb": "Buccaneers",
    
    # Bears
    "bears": "Bears",
    "chicago bears": "Bears",
    "chicago": "Bears",
    "chi": "Bears",
}


def normalize_team(name: str, sport: str = "nba") -> str:
    """Normalize team/competitor name.

    For team sports we map known aliases. For UFC we do a conservative
    normalization (lower/strip punctuation) for name matching.
    """
    if not name:
        return ""

    sport_l = sport.lower()

    if sport_l == "ufc":
        cleaned = (
            name.lower()
            .replace(".", "")
            .replace("'", "")
            .replace("-", " ")
            .replace("  ", " ")
            .strip()
        )
        return cleaned

    # Only NBA/NFL currently have explicit alias tables.
    # Other sports should not fall back to the NFL alias list (that caused noisy
    # logs and poor matching for e.g. soccer).
    cleaned = name.lower().strip()
    if sport_l == "nba":
        aliases = NBA_TEAM_ALIASES
    elif sport_l == "nfl":
        aliases = NFL_TEAM_ALIASES
    else:
        # Best-effort normalization without aliasing or warning spam.
        return str(name).strip().title()

    # Direct lookup
    if cleaned in aliases:
        return aliases[cleaned]

    # Try substring matching for partial names
    for alias, canonical in aliases.items():
        if alias in cleaned or cleaned in alias:
            return canonical

    # Return original with title case if no match
    logger.warning(f"Unknown team name: {name} (sport: {sport})")
    return name.title()


def extract_teams_from_kalshi_title(title: str) -> tuple[Optional[str], Optional[str]]:
    """Extract competitor names from a Kalshi market title.

    Supported formats:
      - Team sports: "Cleveland at Portland Winner?" -> (away, home)
      - UFC/MMA:     "Fighter A vs Fighter B" (or "vs.") -> (away, home)

    Returns:
        Tuple of (away, home) or (None, None) if parsing fails.
    """
    if not title:
        return None, None

    cleaned = title.replace(" Winner?", "").strip()

    # Classic team-sports format
    if " at " in cleaned:
        parts = cleaned.split(" at ")
        if len(parts) == 2:
            return parts[0].strip(), parts[1].strip()

    # UFC/MMA style
    for sep in (" vs ", " vs. ", " v ", " v. "):
        if sep in cleaned:
            parts = cleaned.split(sep)
            if len(parts) == 2:
                return parts[0].strip(), parts[1].strip()

    return None, None


class GameMarketMatcher:
    """Matches ESPN games with Kalshi markets."""
    
    def __init__(self):
        pass
    
    def match_games_to_markets(
        self,
        games: list[dict],
        markets: list[dict],
        sport: str = "nba"
    ) -> dict:
        """Match ESPN games with Kalshi markets.
        
        Args:
            games: List of ESPN game dicts
            markets: List of Kalshi market dicts
            sport: "nba" or "nfl"
        
        Returns:
            Dict with:
                - matched: list of paired game/market dicts
                - unmatched_games: list of games without markets
                - unmatched_markets: list of markets without live games
        """
        matched = []
        unmatched_games = []
        used_market_ids = set()
        
        # Build market lookup by normalized team names
        market_lookup = {}  # (home_norm, away_norm) -> market_data
        
        for market in markets:
            if market.get("sport", "").lower() != sport.lower():
                continue
                
            title = market.get("title", "")
            away_raw, home_raw = extract_teams_from_kalshi_title(title)
            
            if not away_raw or not home_raw:
                continue
            
            away_norm = normalize_team(away_raw, sport)
            home_norm = normalize_team(home_raw, sport)
            
            # Store both orderings for flexible matching
            key = (home_norm, away_norm)
            market_lookup[key] = market
        
        # Match each game
        for game in games:
            home_raw = game.get("home_team", "")
            away_raw = game.get("away_team", "")
            
            home_norm = normalize_team(home_raw, sport)
            away_norm = normalize_team(away_raw, sport)
            
            # Try to find matching market
            key = (home_norm, away_norm)
            market = market_lookup.get(key)
            
            if market:
                used_market_ids.add(market.get("market_id"))
                paired = self._create_paired_record(game, market, sport)
                matched.append(paired)
            else:
                # Game with no market
                unmatched_games.append(game)
        
        # Find markets without live games
        unmatched_markets = []
        for market in markets:
            if market.get("sport", "").lower() != sport.lower():
                continue
            if market.get("market_id") not in used_market_ids:
                # Check if we have basic info
                title = market.get("title", "")
                away_raw, home_raw = extract_teams_from_kalshi_title(title)
                if away_raw and home_raw:
                    unmatched_markets.append({
                        "market_id": market.get("market_id"),
                        "home_team": home_raw,
                        "away_team": away_raw,
                        "close_time": market.get("close_time"),
                        "yes_bid": market.get("yes_bid"),
                        "yes_ask": market.get("yes_ask"),
                    })
        
        return {
            "matched": matched,
            "unmatched_games": unmatched_games,
            "unmatched_markets": unmatched_markets,
        }
    
    def _create_paired_record(self, game: dict, market: dict, sport: str) -> dict:
        """Create a paired game/market record."""
        # Determine which market side is home/away
        title = market.get("title", "")
        away_raw, home_raw = extract_teams_from_kalshi_title(title)
        
        return {
            "game_id": game.get("game_id"),
            "sport": sport,
            "home_team": game.get("home_team"),
            "away_team": game.get("away_team"),
            "home_score": game.get("home_score", 0),
            "away_score": game.get("away_score", 0),
            "quarter": game.get("quarter"),
            "time_remaining": game.get("time_remaining"),
            "possession": game.get("possession"),
            # Kalshi data - the market shown is for home team
            "kalshi_market_id": market.get("market_id"),
            "kalshi_event_ticker": market.get("event_ticker") or market.get("eventTicker"),
            "kalshi_home_yes_bid": market.get("yes_bid"),
            "kalshi_home_yes_ask": market.get("yes_ask"),
            # Away is complement (1 - home)
            "kalshi_away_yes_bid": round(1.0 - market.get("yes_ask", 0), 2) if market.get("yes_ask") else None,
            "kalshi_away_yes_ask": round(1.0 - market.get("yes_bid", 0), 2) if market.get("yes_bid") else None,
            "kalshi_volume": market.get("volume", 0),
        }
