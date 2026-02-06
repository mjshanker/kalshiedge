"""Pre-game edge scanner - finds edges before games start."""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

from kalshi_client import KalshiClient
from pregame_model import (
    fetch_nba_team_ratings,
    fetch_soccer_team_ratings,
    calculate_pregame_win_prob,
    get_team_rating,
    normalize_team_name,
)
from alerter import format_alert_message
from edge_calculator import calculate_position_size
from config import BANKROLL

logger = logging.getLogger(__name__)

# Minimum edge for pre-game alerts (higher than live due to uncertainty)
PREGAME_EDGE_THRESHOLD = 0.10  # 10%


class PregameScanner:
    """Scans for pre-game edges by comparing ratings to market odds."""
    
    def __init__(
        self,
        sports: list[str] = None,
        edge_threshold: float = PREGAME_EDGE_THRESHOLD,
        alert_callback=None,
    ):
        self.sports = sports or ["nba"]
        self.edge_threshold = edge_threshold
        self.alert_callback = alert_callback
        
        self.kalshi = KalshiClient()
        self.nba_ratings = {}
        self.soccer_ratings = {}
        
        # Track alerted markets to avoid duplicates
        self.alerted_markets = set()
    
    async def refresh_ratings(self):
        """Fetch fresh team ratings."""
        if "nba" in self.sports or "all" in self.sports:
            self.nba_ratings = await fetch_nba_team_ratings()
            logger.info(f"Loaded {len(self.nba_ratings)} NBA team ratings")
        
        if "soccer" in self.sports or "all" in self.sports:
            epl = await fetch_soccer_team_ratings("epl")
            laliga = await fetch_soccer_team_ratings("laliga")
            self.soccer_ratings = {**epl, **laliga}
            logger.info(f"Loaded {len(self.soccer_ratings)} soccer team ratings")
    
    async def scan(self) -> list[dict]:
        """Scan for pre-game edges.
        
        Returns list of edge opportunities.
        """
        edges = []
        
        if "nba" in self.sports or "all" in self.sports:
            nba_edges = await self._scan_nba()
            edges.extend(nba_edges)
        
        if "soccer" in self.sports or "all" in self.sports:
            soccer_edges = await self._scan_soccer()
            edges.extend(soccer_edges)
        
        return edges
    
    async def _scan_nba(self) -> list[dict]:
        """Scan NBA markets for edges."""
        if not self.nba_ratings:
            await self.refresh_ratings()
        
        markets = await self.kalshi.fetch_nba_markets()
        edges = []
        
        # Group markets by event
        events = {}
        for m in markets:
            event_id = m.get("event_ticker", "")
            if event_id not in events:
                events[event_id] = []
            events[event_id].append(m)
        
        for event_id, event_markets in events.items():
            edge = self._analyze_event(event_markets, self.nba_ratings, "NBA")
            if edge:
                edges.append(edge)
        
        return edges
    
    async def _scan_soccer(self) -> list[dict]:
        """Scan soccer markets for edges."""
        if not self.soccer_ratings:
            await self.refresh_ratings()
        
        markets = await self.kalshi.fetch_soccer_markets()
        edges = []
        
        events = {}
        for m in markets:
            event_id = m.get("event_ticker", "")
            if event_id not in events:
                events[event_id] = []
            events[event_id].append(m)
        
        for event_id, event_markets in events.items():
            edge = self._analyze_event(event_markets, self.soccer_ratings, "Soccer")
            if edge:
                edges.append(edge)
        
        return edges
    
    def _analyze_event(
        self,
        markets: list[dict],
        ratings: dict,
        sport: str,
    ) -> Optional[dict]:
        """Analyze a single event for edges."""
        if not markets:
            return None
        
        # Parse teams from title (e.g., "Cleveland at Portland Winner?")
        title = markets[0].get("title", "")
        event_name = markets[0].get("event_name", title)
        
        # Extract home/away teams
        home_team, away_team = self._parse_teams(event_name)
        if not home_team or not away_team:
            return None
        
        # Get ratings
        home_rating = get_team_rating(ratings, home_team)
        away_rating = get_team_rating(ratings, away_team)
        
        if home_rating is None or away_rating is None:
            return None
        
        # Calculate model probability
        probs = calculate_pregame_win_prob(home_rating, away_rating)
        model_home = probs["home_win"]
        model_away = probs["away_win"]
        
        # Find best market price
        best_edge = None
        best_edge_val = 0
        
        for m in markets:
            market_id = m.get("market_id", "")
            title = m.get("title", "")
            
            # Determine which team this market is for using ticker suffix
            # Ticker format: KXNBAGAME-26FEB01BKNDET-DET
            market_team = None
            if "-" in market_id:
                suffix = market_id.split("-")[-1].lower()
                
                # Match suffix to home or away team
                home_norm = home_team.lower().replace(" ", "")
                away_norm = away_team.lower().replace(" ", "")
                
                if suffix in home_norm or home_norm.startswith(suffix):
                    market_team = "home"
                elif suffix in away_norm or away_norm.startswith(suffix):
                    market_team = "away"
                else:
                    # Try abbreviation matching via ratings
                    suffix_rating = get_team_rating(ratings, suffix)
                    if suffix_rating:
                        if abs(suffix_rating - home_rating) < 0.01:
                            market_team = "home"
                        elif abs(suffix_rating - away_rating) < 0.01:
                            market_team = "away"
            
            if market_team == "home":
                model_prob = model_home
                team = home_team
            elif market_team == "away":
                model_prob = model_away
                team = away_team
            else:
                # Fallback: skip this market
                continue
            
            # Get market price (use ask for buying YES)
            market_price = m.get("yes_ask", 0)
            if market_price <= 0:
                continue
            
            # Calculate edge
            edge = model_prob - market_price
            
            if edge > self.edge_threshold and edge > best_edge_val:
                # Skip if already alerted
                if market_id in self.alerted_markets:
                    continue
                
                # Calculate Kelly bet size
                # Kelly formula: (bp - q) / b where b = payout odds, p = prob, q = 1-p
                if market_price > 0:
                    b = (1 - market_price) / market_price  # Payout odds
                    p = model_prob
                    q = 1 - model_prob
                    kelly_full = (b * p - q) / b if b > 0 else 0
                    kelly_frac = max(0, kelly_full * 0.25)  # Quarter Kelly
                    kelly_dollars = kelly_frac * BANKROLL
                else:
                    kelly_frac = 0
                    kelly_dollars = 0
                
                best_edge = {
                    "sport": sport,
                    "event": event_name,
                    "team": team,
                    "market_id": market_id,
                    "model_prob": model_prob,
                    "market_price": market_price,
                    "edge": edge,
                    "kelly_bet": kelly_dollars,
                    "kelly_fraction": kelly_frac,
                    "home_rating": home_rating,
                    "away_rating": away_rating,
                    "pregame": True,
                    "close_time": m.get("close_time", ""),
                }
                best_edge_val = edge
        
        return best_edge
    
    def _parse_teams(self, event_name: str) -> tuple[Optional[str], Optional[str]]:
        """Parse home and away teams from event name."""
        # Formats: "Cleveland at Portland" or "Team A vs Team B"
        
        event_name = event_name.replace(" Winner?", "").strip()
        
        if " at " in event_name:
            parts = event_name.split(" at ")
            if len(parts) == 2:
                return parts[1].strip(), parts[0].strip()  # home, away
        
        if " vs " in event_name:
            parts = event_name.split(" vs ")
            if len(parts) == 2:
                return parts[0].strip(), parts[1].strip()  # home, away
        
        if " @ " in event_name:
            parts = event_name.split(" @ ")
            if len(parts) == 2:
                return parts[1].strip(), parts[0].strip()
        
        return None, None
    
    async def scan_and_alert(self) -> int:
        """Scan for edges and send alerts. Returns count of alerts sent."""
        edges = await self.scan()
        
        if not edges:
            logger.info("No pre-game edges found")
            return 0
        
        alerts_sent = 0
        
        for edge in edges:
            # Format alert message
            msg = self._format_pregame_alert(edge)
            
            logger.info(f"Pre-game edge: {edge['team']} +{edge['edge']*100:.1f}%")
            
            if self.alert_callback:
                try:
                    # Send as a simple message (pre-game alerts use different format)
                    if asyncio.iscoroutinefunction(self.alert_callback):
                        await self.alert_callback(msg)
                    else:
                        self.alert_callback(msg)
                    self.alerted_markets.add(edge["market_id"])
                    alerts_sent += 1
                except TypeError:
                    # Callback might have different signature, try print
                    logger.info(f"Alert: {msg}")
                    alerts_sent += 1
                except Exception as e:
                    logger.error(f"Failed to send alert: {e}")
        
        return alerts_sent
    
    def _format_pregame_alert(self, edge: dict) -> str:
        """Format a pre-game edge alert."""
        sport_emoji = {"NBA": "🏀", "Soccer": "⚽", "NFL": "🏈"}.get(edge["sport"], "🎯")
        
        # Format game time
        game_time_str = ""
        close_time = edge.get("close_time", "")
        if close_time:
            try:
                # Parse ISO format: "2026-02-03T03:10:00Z"
                from datetime import datetime
                game_dt = datetime.fromisoformat(close_time.replace("Z", "+00:00"))
                # Format as "Mon Feb 3, 7:10pm PT"
                pt_offset = -8  # Pacific Time offset from UTC
                game_dt_pt = game_dt.replace(tzinfo=None) + __import__('datetime').timedelta(hours=pt_offset)
                game_time_str = game_dt_pt.strftime("%a %b %-d, %-I:%M%p PT")
            except Exception:
                game_time_str = close_time[:16] if len(close_time) > 16 else close_time
        
        time_line = f"📅 {game_time_str}\n" if game_time_str else ""
        
        # Build Kalshi link if market_id available
        market_id = edge.get('market_id', '')
        market_line = ""
        if market_id:
            kalshi_url = f"https://kalshi.com/markets/{market_id}"
            market_line = f"\n<a href=\"{kalshi_url}\">📊 View on Kalshi</a>\n"
        
        return (
            f"{sport_emoji} PRE-GAME EDGE: {edge['event']}\n"
            f"{time_line}\n"
            f"Bet: YES on {edge['team']}\n"
            f"Model: {edge['model_prob']*100:.0f}% | Market: {edge['market_price']*100:.0f}¢\n"
            f"Edge: +{edge['edge']*100:.1f}%\n"
            f"Kelly: ${edge['kelly_bet']:.0f} ({edge['kelly_fraction']*100:.1f}%)\n"
            f"{market_line}\n"
            f"⚠️ Pre-game (higher uncertainty)"
        )
