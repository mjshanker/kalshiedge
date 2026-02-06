"""Polymarket API Client - Fetch prediction market data."""

import asyncio
import logging
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)

# Polymarket CLOB API (no auth needed for reading)
POLYMARKET_API = "https://clob.polymarket.com"
GAMMA_API = "https://gamma-api.polymarket.com"


class PolymarketClient:
    """Client for fetching Polymarket prediction market data."""
    
    def __init__(self, timeout: float = 10.0):
        self.timeout = aiohttp.ClientTimeout(total=timeout)
    
    async def fetch_markets(self, limit: int = 100, active: bool = True) -> list[dict]:
        """Fetch active markets from Polymarket.
        
        Returns list of market dicts with:
            - condition_id: str
            - question: str
            - outcomes: list[str]
            - outcome_prices: list[float]
            - volume: float
        """
        url = f"{GAMMA_API}/markets"
        params = {
            "limit": limit,
            "active": str(active).lower(),
            "closed": "false",
        }
        
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url, params=params) as response:
                    if response.status != 200:
                        logger.warning(f"Polymarket API returned {response.status}")
                        return []
                    
                    data = await response.json()
                    return self._parse_markets(data)
        except Exception as e:
            logger.warning(f"Polymarket fetch failed: {e}")
            return []
    
    async def search_markets(self, query: str, limit: int = 20) -> list[dict]:
        """Search for markets by keyword."""
        url = f"{GAMMA_API}/markets"
        params = {
            "limit": limit,
            "active": "true",
            "closed": "false",
        }
        
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url, params=params) as response:
                    if response.status != 200:
                        return []
                    
                    data = await response.json()
                    markets = self._parse_markets(data)
                    
                    # Filter by query
                    query_lower = query.lower()
                    return [
                        m for m in markets
                        if query_lower in m.get("question", "").lower()
                    ]
        except Exception as e:
            logger.warning(f"Polymarket search failed: {e}")
            return []
    
    async def fetch_sports_markets(self) -> list[dict]:
        """Fetch sports-related markets."""
        # Polymarket tags markets by category
        all_markets = await self.fetch_markets(limit=200)
        
        sports_keywords = [
            "super bowl", "nfl", "nba", "mlb", "nhl",
            "lakers", "celtics", "chiefs", "eagles", "49ers",
            "warriors", "knicks", "bulls", "heat",
            "premier league", "champions league", "world cup",
            "soccer", "football", "basketball", "baseball",
        ]
        
        sports = []
        for m in all_markets:
            question = m.get("question", "").lower()
            if any(kw in question for kw in sports_keywords):
                sports.append(m)
        
        return sports
    
    def _parse_markets(self, data: list) -> list[dict]:
        """Parse Polymarket API response."""
        markets = []
        
        for item in data:
            try:
                # Extract outcomes and prices
                outcomes = []
                prices = []
                
                # Gamma API format
                if "outcomes" in item:
                    outcomes = item.get("outcomes", [])
                    # Prices might be in outcomePrices or need to be fetched
                    prices_str = item.get("outcomePrices", "")
                    if prices_str:
                        try:
                            # Format: "[\"0.52\",\"0.48\"]"
                            import json
                            prices = [float(p) for p in json.loads(prices_str)]
                        except:
                            prices = []
                
                markets.append({
                    "condition_id": item.get("conditionId", item.get("id", "")),
                    "question": item.get("question", ""),
                    "outcomes": outcomes if isinstance(outcomes, list) else [outcomes],
                    "outcome_prices": prices,
                    "volume": float(item.get("volume", 0) or 0),
                    "liquidity": float(item.get("liquidity", 0) or 0),
                    "end_date": item.get("endDate", ""),
                    "slug": item.get("slug", ""),
                })
            except Exception as e:
                logger.debug(f"Failed to parse market: {e}")
                continue
        
        return markets
    
    async def get_super_bowl_market(self) -> Optional[dict]:
        """Get Super Bowl winner market."""
        markets = await self.search_markets("super bowl")
        
        # Look for the main Super Bowl winner market
        for m in markets:
            q = m.get("question", "").lower()
            if "win" in q and "super bowl" in q:
                return m
        
        return markets[0] if markets else None
    
    async def get_nba_champion_market(self) -> Optional[dict]:
        """Get NBA championship market."""
        markets = await self.search_markets("nba champion")
        return markets[0] if markets else None
