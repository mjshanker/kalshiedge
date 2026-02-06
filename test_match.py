#!/usr/bin/env python3
"""Test script for ESPN-Kalshi game matching."""

import argparse
import asyncio
import logging

from espn_client import ESPNClient
from kalshi_client import KalshiClient
from matcher import GameMarketMatcher

# Set up logging
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def format_price(price: float) -> str:
    """Format price as dollar amount."""
    if price is None:
        return "N/A"
    return f"${price:.2f}"


def format_volume(vol: int) -> str:
    """Format volume with commas."""
    return f"{vol:,}"


async def main(sport: str = "nba"):
    espn = ESPNClient()
    kalshi = KalshiClient()
    matcher = GameMarketMatcher()
    
    # Fetch data
    print(f"Fetching {sport.upper()} data...")
    
    if sport == "nba":
        games = await espn.fetch_live_nba_games()
        markets = await kalshi.fetch_nba_markets()
    else:
        games = await espn.fetch_live_nfl_games()
        markets = await kalshi.fetch_nfl_markets()
    
    print(f"  ESPN: {len(games)} live games")
    print(f"  Kalshi: {len(markets)} active markets")
    print()
    
    # Match
    result = matcher.match_games_to_markets(games, markets, sport)
    
    matched = result["matched"]
    unmatched_games = result["unmatched_games"]
    unmatched_markets = result["unmatched_markets"]
    
    # Print matched games
    if matched:
        print(f"Matched {len(matched)} of {len(games)} live {sport.upper()} games to Kalshi markets:")
        for m in matched:
            away = m["away_team"]
            home = m["home_team"]
            quarter = m["quarter"]
            time_left = m["time_remaining"]
            away_score = m["away_score"]
            home_score = m["home_score"]
            bid = format_price(m["kalshi_home_yes_bid"])
            ask = format_price(m["kalshi_home_yes_ask"])
            vol = format_volume(m["kalshi_volume"])
            
            print(f"  - {away} vs {home} | {quarter} {time_left} | {away_score}-{home_score} | Market: {bid}/{ask} | Vol: {vol}")
    else:
        print(f"No matched games (0 of {len(games)} live games)")
    
    print()
    
    # Print unmatched games
    if unmatched_games:
        print(f"Unmatched games (no Kalshi market):")
        for g in unmatched_games:
            away = g["away_team"]
            home = g["home_team"]
            print(f"  - {away} vs {home}")
    
    # Print unmatched markets
    if unmatched_markets:
        print(f"Unmatched markets (game not live):")
        for m in unmatched_markets[:10]:  # Limit to 10
            away = m["away_team"]
            home = m["home_team"]
            close = m.get("close_time", "")[:10] if m.get("close_time") else "?"
            print(f"  - {away} at {home} (closes {close})")
        if len(unmatched_markets) > 10:
            print(f"  ... and {len(unmatched_markets) - 10} more")
    
    print()
    
    # Summary
    total_games = len(games)
    matched_count = len(matched)
    if total_games > 0:
        match_rate = matched_count / total_games * 100
        print(f"Match rate: {matched_count}/{total_games} ({match_rate:.0f}%)")
    else:
        print("No live games to match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test ESPN-Kalshi game matching")
    parser.add_argument("--nfl", action="store_true", help="Match NFL instead of NBA")
    args = parser.parse_args()

    sport = "nfl" if args.nfl else "nba"
    asyncio.run(main(sport=sport))
