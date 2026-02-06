#!/usr/bin/env python3
"""Test script for game scheduler."""

import asyncio
from datetime import datetime, timezone

from scheduler import GameScheduler


async def test_schedule_fetch():
    """Test fetching real schedules."""
    print("=" * 60)
    print("Game Scheduler Test")
    print("=" * 60)
    print()
    
    # Test NBA schedule
    print("Fetching NBA schedule...")
    scheduler = GameScheduler(sports=["nba"])
    games = await scheduler.refresh_schedule()
    
    print(f"Found {len(games)} NBA games")
    
    live = scheduler.active_games()
    upcoming = scheduler.upcoming_games()
    
    print(f"  Live: {len(live)}")
    print(f"  Upcoming: {len(upcoming)}")
    print(f"  Final: {len(games) - len(live) - len(upcoming)}")
    print()
    
    # Show games
    for game in games[:10]:
        time_str = game.start_time.strftime("%Y-%m-%d %H:%M UTC")
        status_emoji = {"in_progress": "🔴", "scheduled": "⏳", "final": "✅"}.get(game.status, "")
        print(f"  {status_emoji} {time_str}: {game.away_team} @ {game.home_team}")
    
    if len(games) > 10:
        print(f"  ... and {len(games) - 10} more")
    print()
    
    # Test NFL schedule
    print("Fetching NFL schedule...")
    scheduler_nfl = GameScheduler(sports=["nfl"])
    nfl_games = await scheduler_nfl.refresh_schedule()
    print(f"Found {len(nfl_games)} NFL games")
    for game in nfl_games[:5]:
        time_str = game.start_time.strftime("%Y-%m-%d %H:%M UTC")
        print(f"  {game.status}: {time_str}: {game.away_team} @ {game.home_team}")
    print()
    
    # Test soccer schedule
    print("Fetching Soccer schedule...")
    scheduler_soccer = GameScheduler(sports=["soccer"])
    soccer_games = await scheduler_soccer.refresh_schedule()
    print(f"Found {len(soccer_games)} soccer games")
    for game in soccer_games[:5]:
        time_str = game.start_time.strftime("%Y-%m-%d %H:%M UTC")
        print(f"  {game.status}: {time_str}: {game.away_team} @ {game.home_team}")
    print()
    
    return games


async def test_scheduler_logic():
    """Test scheduler decision logic."""
    print("=" * 60)
    print("Scheduler Logic Test")
    print("=" * 60)
    print()
    
    scheduler = GameScheduler(sports=["nba", "nfl"])
    await scheduler.refresh_schedule()
    
    print(f"Should be running now: {scheduler.should_be_running()}")
    
    next_game = scheduler.next_game_start()
    if next_game:
        now = datetime.now(timezone.utc)
        time_until = next_game - now
        hours = time_until.total_seconds() / 3600
        print(f"Next game starts: {next_game.strftime('%Y-%m-%d %H:%M UTC')}")
        print(f"Time until next game: {hours:.1f} hours")
    else:
        print("No upcoming games found")
    
    sleep_duration = scheduler.get_sleep_duration()
    print(f"Recommended sleep: {sleep_duration:.0f} seconds ({sleep_duration/60:.1f} minutes)")
    print()
    
    # Print full schedule
    scheduler.print_schedule()
    
    return True


async def test_all_sports():
    """Test combined schedule for all sports."""
    print()
    print("=" * 60)
    print("All Sports Combined Schedule")
    print("=" * 60)
    print()
    
    scheduler = GameScheduler(sports=["nba", "nfl", "soccer"])
    games = await scheduler.refresh_schedule()
    
    print(f"Total games across all sports: {len(games)}")
    
    # Group by sport
    by_sport = {}
    for game in games:
        sport = game.sport
        if sport not in by_sport:
            by_sport[sport] = []
        by_sport[sport].append(game)
    
    for sport, sport_games in sorted(by_sport.items()):
        live = sum(1 for g in sport_games if g.is_live)
        upcoming = sum(1 for g in sport_games if g.is_upcoming)
        print(f"  {sport.upper()}: {len(sport_games)} games ({live} live, {upcoming} upcoming)")
    
    print()
    scheduler.print_schedule()
    
    return True


async def main():
    """Run all tests."""
    games = await test_schedule_fetch()
    await test_scheduler_logic()
    await test_all_sports()
    
    print()
    print("=" * 60)
    print("✓ Scheduler tests complete")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    asyncio.run(main())
