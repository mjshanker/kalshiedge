# game_schedule.py
"""
Fetch game schedules to determine report timing.

Gets first and last game times for NBA/NFL to schedule:
- Pre-game report: 5 minutes before first game
- End-of-day report: 30 minutes after last game ends
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple
import aiohttp

logger = logging.getLogger(__name__)

ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/scoreboard"


async def fetch_espn_schedule(sport: str = "basketball", league: str = "nba") -> dict:
    """Fetch today's schedule from ESPN."""
    url = ESPN_SCOREBOARD_URL.format(sport=sport, league=league)
    
    async with aiohttp.ClientSession() as session:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 200:
                return await resp.json()
            return {}


def parse_game_times(data: dict) -> list[datetime]:
    """Extract game start times from ESPN response."""
    times = []
    
    events = data.get("events", [])
    for event in events:
        date_str = event.get("date")
        if date_str:
            try:
                # ESPN returns ISO format
                dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                times.append(dt)
            except (ValueError, TypeError):
                pass
    
    return sorted(times)


async def get_todays_game_window(sports: list[str] = None) -> Tuple[Optional[datetime], Optional[datetime]]:
    """
    Get first and last game times for today.
    
    Returns:
        (first_game_time, last_game_end_estimate)
        Both in UTC. Returns (None, None) if no games today.
    """
    if sports is None:
        sports = ["nba", "nfl"]
    
    all_times = []
    today = datetime.now(timezone.utc).date()
    
    sport_configs = {
        "nba": ("basketball", "nba", 2.5),  # ~2.5 hour games
        "nfl": ("football", "nfl", 3.5),     # ~3.5 hour games
    }
    
    for sport in sports:
        if sport not in sport_configs:
            continue
        
        sport_type, league, duration_hours = sport_configs[sport]
        
        try:
            data = await fetch_espn_schedule(sport_type, league)
            times = parse_game_times(data)
            
            for t in times:
                # Only include games from today (or that started today and might still be running)
                game_date = t.date()
                if game_date == today or (game_date == today - timedelta(days=1) and t + timedelta(hours=duration_hours) > datetime.now(timezone.utc)):
                    all_times.append((t, duration_hours))
                
        except Exception as e:
            logger.warning(f"Failed to fetch {sport} schedule: {e}")
    
    if not all_times:
        return None, None
    
    # Sort by start time
    all_times.sort(key=lambda x: x[0])
    
    first_game = all_times[0][0]
    
    # Last game end = last start + duration
    last_start, last_duration = all_times[-1]
    last_game_end = last_start + timedelta(hours=last_duration)
    
    return first_game, last_game_end


async def get_report_times() -> Tuple[Optional[datetime], Optional[datetime]]:
    """
    Get scheduled times for pre-game and EOD reports.
    
    Returns:
        (pregame_report_time, eod_report_time)
        pregame = 5 min before first game
        eod = 30 min after estimated last game end
    """
    first_game, last_game_end = await get_todays_game_window()
    
    if first_game is None:
        return None, None
    
    pregame_time = first_game - timedelta(minutes=5)
    eod_time = last_game_end + timedelta(minutes=30)
    
    return pregame_time, eod_time


def format_time_pt(dt: datetime) -> str:
    """Format datetime in PT for display."""
    pt_offset = timedelta(hours=-8)  # PST
    pt_time = dt + pt_offset
    return pt_time.strftime("%I:%M %p PT")


async def main():
    """Test the schedule fetcher."""
    first, last = await get_todays_game_window()
    
    if first:
        print(f"First game: {first.isoformat()} ({format_time_pt(first)})")
        print(f"Last game end: {last.isoformat()} ({format_time_pt(last)})")
        
        pre, eod = await get_report_times()
        print(f"\nPre-game report: {format_time_pt(pre)}")
        print(f"EOD report: {format_time_pt(eod)}")
    else:
        print("No games scheduled today")


if __name__ == "__main__":
    asyncio.run(main())
