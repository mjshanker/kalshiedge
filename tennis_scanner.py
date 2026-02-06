#!/usr/bin/env python3
"""Tennis scanner (Sprint 14).

CLI:
  python3 tennis_scanner.py --tomorrow
  python3 tennis_scanner.py --tour atp

Purpose:
- Report active tournaments (and optionally those on tomorrow's calendar)
- This is *not* Kalshi market scanning yet; it is an ESPN schedule/intel helper.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone

from tennis_client import TennisClient


def _to_date(dt_str: str) -> str:
    try:
        return dt_str.split("T")[0]
    except Exception:
        return dt_str


async def main() -> None:
    parser = argparse.ArgumentParser(description="Tennis scanner (ESPN)")
    parser.add_argument("--tour", choices=["atp", "wta"], default="atp")
    parser.add_argument("--tomorrow", action="store_true", help="List tournaments on tomorrow's ESPN calendar")
    args = parser.parse_args()

    client = TennisClient()

    url_tour = args.tour
    matches = await client.fetch_live_matches(url_tour)

    # Active tournaments based on live matches
    active = {}
    for m in matches:
        active.setdefault(m.get("tournament") or "Tennis", 0)
        active[m.get("tournament") or "Tennis"] += 1

    if active:
        print(f"Active {args.tour.upper()} tournaments (live matches):")
        for t, n in sorted(active.items(), key=lambda x: (-x[1], x[0])):
            print(f"- {t}: {n} live match(es)")
    else:
        print(f"No live {args.tour.upper()} matches right now.")

    if not args.tomorrow:
        return

    # Fetch raw scoreboard to inspect tournament calendar ranges
    import aiohttp

    scoreboard_url = (
        "https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard"
        if args.tour == "atp"
        else "https://site.api.espn.com/apis/site/v2/sports/tennis/wta/scoreboard"
    )

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
        async with session.get(scoreboard_url) as resp:
            data = await resp.json()

    tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).date().isoformat()
    tournaments = data.get("events", []) or []

    on_tomorrow = []
    for ev in tournaments:
        cal = ev.get("calendar") or {}
        start = _to_date(cal.get("startDate", ""))
        end = _to_date(cal.get("endDate", ""))
        name = ev.get("name") or ev.get("shortName") or "Tennis"

        if start and end and start <= tomorrow <= end:
            on_tomorrow.append((name, start, end))

    print(f"\nTournaments on tomorrow's calendar ({tomorrow}) [{args.tour.upper()}]:")
    if not on_tomorrow:
        print("- (none found)")
    else:
        for name, start, end in on_tomorrow:
            print(f"- {name} ({start} to {end})")


if __name__ == "__main__":
    asyncio.run(main())
