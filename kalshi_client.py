"""Kalshi API Client - Async client for fetching sports market data."""

import asyncio
import logging
import os
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)

KALSHI_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"

# Series tickers for sports markets
SERIES_NBA_GAME = "KXNBAGAME"
SERIES_NFL_GAME = "KXNFLGAME"

# College basketball / March Madness (set via env because Kalshi naming varies)
SERIES_CBB_GAME = os.getenv("KALSHI_CBB_SERIES", "")

# UFC (best-guess default; can override with env var KALSHI_UFC_SERIES)
SERIES_UFC_FIGHT = os.getenv("KALSHI_UFC_SERIES", "KXUFCFIGHT")

# Soccer series
SERIES_SOCCER = {
    "laliga": "KXLALIGAGAME",
    "epl": "KXEPLGAME",
    "ucl": "KXUCLGAME",
    "bundesliga": "KXBUNDESLIGAGAME",
}


class KalshiClient:
    """Async client for Kalshi market data API.
    
    Note: Reading market data does not require authentication.
    Auth is only needed for trading (not implemented yet).
    """

    def __init__(self, timeout: float = 10.0):
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.base_url = KALSHI_BASE_URL

    async def fetch_nba_markets(self, limit: int = 100) -> list[dict]:
        """
        Fetch active NBA game markets.
        
        Returns:
            List of dicts with market data. Empty list if no markets.
            Each dict contains:
                - market_id: str (ticker)
                - event_name: str
                - yes_bid: float (in dollars, 0-1)
                - yes_ask: float (in dollars, 0-1)
                - volume: int
                - close_time: str (ISO format)
        """
        return await self._fetch_sports_markets(SERIES_NBA_GAME, limit)

    async def fetch_nfl_markets(self, limit: int = 100) -> list[dict]:
        """
        Fetch active NFL game markets.
        
        Returns:
            List of dicts with market data (same format as NBA).
        """
        return await self._fetch_sports_markets(SERIES_NFL_GAME, limit)

    async def fetch_all_sports_markets(self, limit: int = 100) -> list[dict]:
        """Fetch NBA + NFL markets."""
        nba = await self.fetch_nba_markets(limit)
        nfl = await self.fetch_nfl_markets(limit)
        return nba + nfl

    async def fetch_cbb_markets(self, limit: int = 200) -> list[dict]:
        """Fetch active college basketball markets.

        Requires env var KALSHI_CBB_SERIES to be set to the correct series ticker.
        If unset, returns [].
        """
        if not SERIES_CBB_GAME:
            return []
        markets = await self._fetch_sports_markets(SERIES_CBB_GAME, limit)
        for m in markets:
            m["sport"] = "cbb"
        return markets

    async def fetch_ufc_markets(self, limit: int = 200) -> list[dict]:
        """Fetch active UFC fight markets.

        Note: The Kalshi series ticker for UFC can vary; override via env var
        KALSHI_UFC_SERIES if needed.
        """
        markets = await self._fetch_sports_markets(SERIES_UFC_FIGHT, limit)
        for m in markets:
            m["sport"] = "ufc"
        return markets

    async def fetch_soccer_markets(self, leagues: list[str] = None, limit: int = 100) -> list[dict]:
        """
        Fetch active soccer game markets.
        
        Args:
            leagues: List of league codes to check. Default: all available.
                     Options: "laliga", "epl", "ucl", "bundesliga"
            limit: Max markets per league
        
        Returns:
            List of dicts with market data.
        """
        if leagues is None:
            leagues = list(SERIES_SOCCER.keys())
        
        all_markets = []
        
        for league in leagues:
            series_ticker = SERIES_SOCCER.get(league)
            if not series_ticker:
                continue
            
            markets = await self._fetch_sports_markets(series_ticker, limit)
            
            # Add league info
            for m in markets:
                m["sport"] = "soccer"
                m["league"] = league
            
            all_markets.extend(markets)
        
        return all_markets

    async def _fetch_sports_markets(self, series_ticker: str, limit: int) -> list[dict]:
        """Fetch markets for a specific series."""
        url = f"{self.base_url}/markets"
        params = {
            "series_ticker": series_ticker,
            "status": "open",
            "limit": limit,
        }
        
        data = await self._fetch_with_retry(url, params)
        if data is None:
            return []

        return self._parse_markets(data, series_ticker)

    async def _fetch_with_retry(self, url: str, params: dict, retries: int = 1) -> Optional[dict]:
        """Fetch data with retry on failure."""
        for attempt in range(retries + 1):
            try:
                async with aiohttp.ClientSession(timeout=self.timeout) as session:
                    async with session.get(url, params=params) as response:
                        if response.status == 200:
                            return await response.json()
                        elif response.status == 401:
                            logger.error("Kalshi API: Unauthorized (shouldn't happen for public endpoints)")
                            return None
                        else:
                            logger.warning(f"Kalshi API returned status {response.status}")
            except aiohttp.ClientError as e:
                logger.warning(f"Kalshi API request failed (attempt {attempt + 1}): {e}")
            except asyncio.TimeoutError:
                logger.warning(f"Kalshi API request timed out (attempt {attempt + 1})")

            if attempt < retries:
                await asyncio.sleep(1)

        logger.error("Kalshi API fetch failed after retries")
        return None

    def _parse_markets(self, data: dict, series_ticker: str) -> list[dict]:
        """Parse Kalshi markets response into standardized format."""
        markets = []
        
        for m in data.get("markets", []):
            try:
                # Convert cents to dollars (Kalshi uses 0-100 scale)
                yes_bid = m.get("yes_bid", 0) / 100.0
                yes_ask = m.get("yes_ask", 0) / 100.0
                
                # Determine sport from series
                if series_ticker == SERIES_NBA_GAME:
                    sport = "NBA"
                elif series_ticker == SERIES_NFL_GAME:
                    sport = "NFL"
                elif series_ticker == SERIES_UFC_FIGHT:
                    sport = "UFC"
                else:
                    sport = "soccer"
                
                # Parse event name from title
                title = m.get("title", "")
                event_name = self._parse_event_name(title, m.get("event_ticker", ""))
                
                markets.append({
                    "market_id": m.get("ticker", ""),
                    "event_ticker": m.get("event_ticker", ""),
                    "event_name": event_name,
                    "title": title,
                    "sport": sport,
                    "yes_bid": yes_bid,
                    "yes_ask": yes_ask,
                    "volume": m.get("volume", 0),
                    "close_time": m.get("close_time", ""),
                })
            except Exception as e:
                logger.warning(f"Failed to parse market: {e}")
                continue

        return markets

    def _parse_event_name(self, title: str, event_ticker: str) -> str:
        """Extract a clean event name from title or ticker.
        
        Title format: "Cleveland at Portland Winner?"
        Event ticker format: "KXNBAGAME-26FEB01CLEPOR"
        """
        # Use title if it contains team info
        if " at " in title:
            # "Cleveland at Portland Winner?" -> "Cleveland at Portland"
            return title.replace(" Winner?", "").strip()
        
        # Fall back to event ticker parsing
        # "KXNBAGAME-26FEB01CLEPOR" -> extract team codes
        if "-" in event_ticker:
            parts = event_ticker.split("-")
            if len(parts) >= 2:
                return parts[-1]  # Return the game code part
        
        return title or event_ticker


def check_credentials() -> tuple[bool, str]:
    """Check if Kalshi credentials are configured.
    
    Note: For market data (read-only), no credentials are needed.
    This is for future trading functionality.
    
    Returns:
        Tuple of (credentials_found, message)
    """
    # Check environment variables
    api_key = os.environ.get("KALSHI_API_KEY")
    api_secret = os.environ.get("KALSHI_API_SECRET")
    
    if api_key and api_secret:
        return True, "Credentials found in environment variables"
    
    # Check credentials file
    creds_path = os.path.expanduser("~/.kalshi/credentials.json")
    if os.path.exists(creds_path):
        return True, f"Credentials found at {creds_path}"
    
    return False, (
        "Kalshi credentials not found.\n"
        "For trading, set KALSHI_API_KEY and KALSHI_API_SECRET environment variables,\n"
        "or create ~/.kalshi/credentials.json\n\n"
        "Note: Market data (read-only) does not require authentication."
    )
