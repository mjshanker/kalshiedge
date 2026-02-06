"""Game-Aware Scheduler for Kalshi Edge Detection.

Fetches game schedules and only runs monitoring when games are active.
Sleeps between games to save resources.
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)

# ESPN schedule endpoints
ESPN_SCHEDULE_URLS = {
    "nba": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
    "nfl": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
    "soccer_epl": "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard",
    "soccer_laliga": "https://site.api.espn.com/apis/site/v2/sports/soccer/esp.1/scoreboard",
}


class ScheduledGame:
    """Represents a scheduled game."""
    
    def __init__(
        self,
        game_id: str,
        sport: str,
        home_team: str,
        away_team: str,
        start_time: datetime,
        status: str,  # "scheduled", "in_progress", "final"
    ):
        self.game_id = game_id
        self.sport = sport
        self.home_team = home_team
        self.away_team = away_team
        self.start_time = start_time
        self.status = status
    
    def __repr__(self):
        return f"<Game {self.away_team}@{self.home_team} {self.start_time.strftime('%H:%M')} [{self.status}]>"
    
    @property
    def is_live(self) -> bool:
        return self.status == "in_progress"
    
    @property
    def is_final(self) -> bool:
        return self.status == "final"
    
    @property
    def is_upcoming(self) -> bool:
        return self.status == "scheduled"


class GameScheduler:
    """Schedule-aware game monitoring orchestrator."""
    
    def __init__(
        self,
        sports: list[str] = None,
        pre_game_buffer_minutes: int = 10,
        post_game_buffer_minutes: int = 5,
    ):
        """
        Args:
            sports: List of sports to monitor ["nba", "nfl", "soccer"]
            pre_game_buffer_minutes: Start monitoring this many minutes before first game
            post_game_buffer_minutes: Continue monitoring this many minutes after last game ends
        """
        self.sports = sports or ["nba"]
        self.pre_game_buffer = timedelta(minutes=pre_game_buffer_minutes)
        self.post_game_buffer = timedelta(minutes=post_game_buffer_minutes)
        
        self.games: list[ScheduledGame] = []
        self.last_refresh: Optional[datetime] = None
        self.timeout = aiohttp.ClientTimeout(total=10.0)
    
    async def refresh_schedule(self, dates: list[str] = None) -> list[ScheduledGame]:
        """Fetch game schedules for specified dates.
        
        Args:
            dates: List of dates in YYYYMMDD format. Default: today and tomorrow.
        
        Returns:
            List of ScheduledGame objects
        """
        if dates is None:
            today = datetime.now(timezone.utc)
            tomorrow = today + timedelta(days=1)
            dates = [today.strftime("%Y%m%d"), tomorrow.strftime("%Y%m%d")]
        
        all_games = []
        
        for sport in self.sports:
            # Map sport to ESPN endpoints
            if sport == "soccer":
                endpoints = ["soccer_epl", "soccer_laliga"]
            else:
                endpoints = [sport]
            
            for endpoint in endpoints:
                url = ESPN_SCHEDULE_URLS.get(endpoint)
                if not url:
                    continue
                
                for date in dates:
                    games = await self._fetch_schedule(url, date, sport)
                    all_games.extend(games)
        
        # Sort by start time
        all_games.sort(key=lambda g: g.start_time)
        
        self.games = all_games
        self.last_refresh = datetime.now(timezone.utc)
        
        return all_games
    
    async def _fetch_schedule(self, base_url: str, date: str, sport: str) -> list[ScheduledGame]:
        """Fetch schedule from ESPN for a specific date."""
        url = f"{base_url}?dates={date}"
        
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url) as response:
                    if response.status != 200:
                        logger.warning(f"ESPN schedule returned {response.status}")
                        return []
                    
                    data = await response.json()
                    return self._parse_schedule(data, sport)
                    
        except Exception as e:
            logger.warning(f"Failed to fetch schedule: {e}")
            return []
    
    def _parse_schedule(self, data: dict, sport: str) -> list[ScheduledGame]:
        """Parse ESPN schedule response."""
        games = []
        
        for event in data.get("events", []):
            try:
                game_id = event.get("id", "")
                
                # Get teams
                competitions = event.get("competitions", [])
                if not competitions:
                    continue
                
                competition = competitions[0]
                competitors = competition.get("competitors", [])
                
                home_team = None
                away_team = None
                
                for competitor in competitors:
                    team_name = competitor.get("team", {}).get("shortDisplayName", "Unknown")
                    if competitor.get("homeAway") == "home":
                        home_team = team_name
                    else:
                        away_team = team_name
                
                if not home_team or not away_team:
                    continue
                
                # Get start time
                start_str = event.get("date", "")
                if start_str:
                    # Parse ISO format
                    start_time = datetime.fromisoformat(start_str.replace("Z", "+00:00"))
                else:
                    continue
                
                # Get status
                status_info = event.get("status", {}).get("type", {})
                state = status_info.get("state", "pre")
                
                if state == "in":
                    status = "in_progress"
                elif state == "post":
                    status = "final"
                else:
                    status = "scheduled"
                
                games.append(ScheduledGame(
                    game_id=game_id,
                    sport=sport,
                    home_team=home_team,
                    away_team=away_team,
                    start_time=start_time,
                    status=status,
                ))
                
            except Exception as e:
                logger.warning(f"Failed to parse game: {e}")
                continue
        
        return games
    
    def active_games(self) -> list[ScheduledGame]:
        """Get games currently in progress."""
        return [g for g in self.games if g.is_live]
    
    def upcoming_games(self) -> list[ScheduledGame]:
        """Get games that haven't started yet."""
        return [g for g in self.games if g.is_upcoming]
    
    def next_game_start(self) -> Optional[datetime]:
        """Get start time of next upcoming game."""
        upcoming = self.upcoming_games()
        if upcoming:
            return upcoming[0].start_time
        return None
    
    def should_be_running(self) -> bool:
        """Check if we should be actively monitoring.
        
        Returns True if:
        - Any game is currently live
        - Any game starts within pre_game_buffer
        """
        now = datetime.now(timezone.utc)
        
        # Check for live games
        if self.active_games():
            return True
        
        # Check for upcoming games within buffer
        next_start = self.next_game_start()
        if next_start:
            time_until = next_start - now
            if time_until <= self.pre_game_buffer:
                return True
        
        return False
    
    def time_until_should_run(self) -> Optional[timedelta]:
        """Calculate time until we should start monitoring.
        
        Returns None if we should be running now, or no games scheduled.
        """
        if self.should_be_running():
            return None
        
        next_start = self.next_game_start()
        if not next_start:
            return None
        
        now = datetime.now(timezone.utc)
        wake_time = next_start - self.pre_game_buffer
        
        if wake_time <= now:
            return timedelta(seconds=0)
        
        return wake_time - now
    
    def print_schedule(self):
        """Print formatted schedule to logger."""
        if not self.games:
            logger.info("No games scheduled")
            return
        
        # Group by date
        by_date = {}
        for game in self.games:
            date_str = game.start_time.strftime("%Y-%m-%d")
            if date_str not in by_date:
                by_date[date_str] = []
            by_date[date_str].append(game)
        
        for date_str, games in sorted(by_date.items()):
            # Count by status
            live = sum(1 for g in games if g.is_live)
            upcoming = sum(1 for g in games if g.is_upcoming)
            final = sum(1 for g in games if g.is_final)
            
            status_parts = []
            if live:
                status_parts.append(f"{live} live")
            if upcoming:
                status_parts.append(f"{upcoming} upcoming")
            if final:
                status_parts.append(f"{final} final")
            
            logger.info(f"Schedule {date_str}: {len(games)} games ({', '.join(status_parts)})")
            
            for game in games[:10]:  # Show max 10
                time_str = game.start_time.strftime("%H:%M UTC")
                status_emoji = {"in_progress": "🔴", "scheduled": "⏳", "final": "✅"}.get(game.status, "")
                logger.info(f"  {status_emoji} {time_str}: {game.away_team} @ {game.home_team} ({game.sport.upper()})")
            
            if len(games) > 10:
                logger.info(f"  ... and {len(games) - 10} more")
    
    def get_sleep_duration(self, max_sleep_hours: float = 1.0) -> float:
        """Get recommended sleep duration in seconds.
        
        Args:
            max_sleep_hours: Maximum sleep time before rechecking schedule
        
        Returns:
            Sleep duration in seconds (0 if should be running now)
        """
        if self.should_be_running():
            return 0
        
        time_until = self.time_until_should_run()
        if time_until is None:
            # No games, sleep for max duration then recheck
            return max_sleep_hours * 3600
        
        seconds = time_until.total_seconds()
        max_seconds = max_sleep_hours * 3600
        
        return min(max(0, seconds), max_seconds)
