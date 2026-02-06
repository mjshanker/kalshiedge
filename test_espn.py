#!/usr/bin/env python3
"""Test script for ESPN client (NBA and NFL)."""

import argparse
import asyncio
import logging

from espn_client import ESPNClient

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


async def test_nba():
    """Test NBA game fetching."""
    client = ESPNClient()
    games = await client.fetch_live_nba_games()

    if not games:
        print("No live NBA games right now")
        return

    print(f"Found {len(games)} live game{'s' if len(games) != 1 else ''}:")
    for game in games:
        away = game["away_team"]
        home = game["home_team"]
        away_score = game["away_score"]
        home_score = game["home_score"]
        quarter = game["quarter"]
        time_left = game["time_remaining"]
        possession = game["possession"]

        # Format: "- Lakers vs Celtics | Q3 4:32 | 78-81 | Lakers ball"
        score_str = f"{away_score}-{home_score}"
        possession_str = f"{possession} ball" if possession else "no possession data"
        
        print(f"- {away} vs {home} | {quarter} {time_left} | {score_str} | {possession_str}")


async def test_nfl():
    """Test NFL game fetching."""
    client = ESPNClient()
    games = await client.fetch_live_nfl_games()

    if not games:
        print("No live NFL games right now")
        return

    print(f"Found {len(games)} live game{'s' if len(games) != 1 else ''}:")
    for game in games:
        away = game["away_team"]
        home = game["home_team"]
        away_score = game["away_score"]
        home_score = game["home_score"]
        quarter = game["quarter"]
        time_left = game["time_remaining"]
        possession = game["possession"]
        down = game["down"]
        distance = game["distance"]
        yard_line = game["yard_line"]

        # Format: "- Chiefs vs Eagles | Q2 8:32 | 14-10 | Chiefs ball | 2nd & 7 at KC 35"
        score_str = f"{away_score}-{home_score}"
        possession_str = f"{possession} ball" if possession else "no possession"
        
        # Down and distance
        if down and distance and yard_line:
            down_ord = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}.get(down, f"{down}th")
            situation_str = f"{down_ord} & {distance} at {yard_line}"
        else:
            situation_str = "no situation data"
        
        print(f"- {away} vs {home} | {quarter} {time_left} | {score_str} | {possession_str} | {situation_str}")


def main():
    parser = argparse.ArgumentParser(description="Test ESPN live game client")
    parser.add_argument("--nfl", action="store_true", help="Fetch NFL games instead of NBA")
    parser.add_argument("--nba", action="store_true", help="Fetch NBA games (default)")
    args = parser.parse_args()

    if args.nfl:
        asyncio.run(test_nfl())
    else:
        # Default to NBA (--nba or no flag)
        asyncio.run(test_nba())


if __name__ == "__main__":
    main()
