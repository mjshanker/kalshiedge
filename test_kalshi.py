#!/usr/bin/env python3
"""Test script for Kalshi market data client."""

import argparse
import asyncio
import logging
import sys

from kalshi_client import KalshiClient, check_credentials

# Set up logging
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")


def format_volume(vol: int) -> str:
    """Format volume with commas."""
    return f"{vol:,}"


def format_price(price: float) -> str:
    """Format price as dollar amount."""
    return f"${price:.2f}"


async def main(sport: str = "all", check_auth: bool = False):
    # Optionally check credentials (not needed for read-only)
    if check_auth:
        has_creds, message = check_credentials()
        if not has_creds:
            print(message)
            # Don't exit - we can still read market data
            print("\nContinuing with read-only access...\n")
    
    client = KalshiClient()
    
    try:
        if sport == "nba":
            markets = await client.fetch_nba_markets()
        elif sport == "nfl":
            markets = await client.fetch_nfl_markets()
        else:
            markets = await client.fetch_all_sports_markets()
    except Exception as e:
        logging.error(f"Failed to fetch markets: {e}")
        sys.exit(1)

    if not markets:
        if sport == "nba":
            print("No active NBA markets right now")
        elif sport == "nfl":
            print("No active NFL markets right now")
        else:
            print("No active sports markets right now")
        return

    print(f"Found {len(markets)} active {sport.upper() if sport != 'all' else 'sports'} market{'s' if len(markets) != 1 else ''}:")
    
    # Group by event to avoid showing duplicate sides
    events_seen = set()
    for market in markets:
        event = market["event_ticker"]
        if event in events_seen:
            continue
        events_seen.add(event)
        
        name = market["event_name"]
        sport_tag = f"({market['sport']})" if sport == "all" else ""
        bid = format_price(market["yes_bid"])
        ask = format_price(market["yes_ask"])
        vol = format_volume(market["volume"])
        
        print(f"- {name} {sport_tag} | Bid: {bid} | Ask: {ask} | Vol: {vol}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Kalshi market data client")
    parser.add_argument("--nba", action="store_true", help="Fetch only NBA markets")
    parser.add_argument("--nfl", action="store_true", help="Fetch only NFL markets")
    parser.add_argument("--check-auth", action="store_true", help="Check if credentials are configured")
    args = parser.parse_args()

    if args.nba:
        sport = "nba"
    elif args.nfl:
        sport = "nfl"
    else:
        sport = "all"

    asyncio.run(main(sport=sport, check_auth=args.check_auth))
