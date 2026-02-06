#!/usr/bin/env python3
"""UFC pre-fight scanner (ESPN card + UFCStats fighter stats + Kalshi odds).

Examples:
  python ufc_scanner.py --event="299"
  python ufc_scanner.py --next

Notes:
- ESPN scoreboard is used to get the fight card.
- UFCStats is used for fighter-level stats (scraped).
- Kalshi UFC series ticker may vary; override with env var KALSHI_UFC_SERIES.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
from typing import Optional

from espn_client import ESPNClient
from kalshi_client import KalshiClient
from matcher import extract_teams_from_kalshi_title, normalize_team
from edge_calculator import calculate_edge
from models.ufc_model import ufc_win_probability
from ufc_client import UFCClient, FighterStats


def _fmt_date(iso: Optional[str]) -> str:
    if not iso:
        return ""
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return dt.strftime("%B %-d, %Y")
    except Exception:
        return iso


def _confidence(model_prob: float, missing_fields: int) -> str:
    if missing_fields >= 6:
        return "LOW"
    if model_prob >= 0.80 or model_prob <= 0.20:
        return "HIGH"
    if model_prob >= 0.65 or model_prob <= 0.35:
        return "MEDIUM"
    return "LOW"


def _missing_count(fs: FighterStats) -> int:
    missing = 0
    # crude heuristic
    for v in [
        fs.age,
        fs.reach_inches,
        fs.sig_strikes_landed_pm,
        fs.sig_strikes_absorbed_pm,
        fs.takedown_avg,
        fs.takedown_defense,
    ]:
        if v in (0, 0.0, None):
            missing += 1
    return missing


def _factors_line(a: FighterStats, b: FighterStats) -> str:
    a_diff = a.sig_strikes_landed_pm - a.sig_strikes_absorbed_pm
    b_diff = b.sig_strikes_landed_pm - b.sig_strikes_absorbed_pm

    return (
        f"Reach {a.reach_inches}\" vs {b.reach_inches}\" (diff {a.reach_inches-b.reach_inches:+d}\"); "
        f"Str diff {a_diff:+.2f}/min vs {b_diff:+.2f}/min; "
        f"TD {a.takedown_avg:.2f}/15 @ {a.takedown_accuracy:.0%} vs def {b.takedown_defense:.0%}"
    )


async def _select_event(events: list[dict], event_arg: Optional[str], next_flag: bool) -> Optional[dict]:
    if not events:
        return None

    if next_flag:
        # Prefer events with any fight state == 'pre', else just first.
        for ev in events:
            fights = ev.get("fights", [])
            if any((f.get("state") == "pre") for f in fights):
                return ev
        return events[0]

    if event_arg:
        token = str(event_arg).strip()
        for ev in events:
            if ev.get("event_id") == token:
                return ev
            name = (ev.get("event_name") or "").lower()
            if f"ufc {token}" in name:
                return ev
        for ev in events:
            if token.lower() in (ev.get("event_name") or "").lower():
                return ev

    return events[0]


async def main():
    parser = argparse.ArgumentParser(description="UFC fight scanner (ESPN + UFCStats + Kalshi)")
    parser.add_argument("--event", type=str, default=None, help="Event number or ESPN event id (e.g. 299)")
    parser.add_argument("--next", action="store_true", help="Use next/upcoming event")
    parser.add_argument("--limit", type=int, default=20, help="Max fights to print")

    args = parser.parse_args()

    espn = ESPNClient()
    ufc = UFCClient()
    kalshi = KalshiClient()

    events = await espn.get_ufc_events()
    ev = await _select_event(events, args.event, args.next)

    if not ev:
        print("No UFC events found on ESPN scoreboard")
        return

    date_str = _fmt_date(ev.get("date"))
    header = f"📊 {ev.get('event_name','UFC')} Analysis"
    if date_str:
        header += f" — {date_str}"
    print(header)

    fights = (ev.get("fights") or [])[: args.limit]

    # Kalshi markets
    markets = await kalshi.fetch_ufc_markets()
    print(f"(Kalshi UFC markets fetched: {len(markets)})")

    # Build lookup by normalized names
    market_lookup = {}
    for m in markets:
        t = m.get("title", "")
        a_raw, b_raw = extract_teams_from_kalshi_title(t)
        if not a_raw or not b_raw:
            continue
        a_n = normalize_team(a_raw, "ufc")
        b_n = normalize_team(b_raw, "ufc")
        market_lookup[(a_n, b_n)] = m
        market_lookup[(b_n, a_n)] = m

    for f in fights:
        away_name = f.get("away_team") or ""
        home_name = f.get("home_team") or ""
        away_id = f.get("away_fighter_id")
        home_id = f.get("home_fighter_id")

        # Fighter stats
        away_stats, home_stats = await asyncio.gather(
            ufc.fetch_fighter_stats(away_name, espn_athlete_id=str(away_id or "")),
            ufc.fetch_fighter_stats(home_name, espn_athlete_id=str(home_id or "")),
        )

        # Model probability for away (to align with printed "A vs B")
        p_away = ufc_win_probability(away_stats, home_stats)

        m = market_lookup.get((normalize_team(away_name, "ufc"), normalize_team(home_name, "ufc")))
        if m:
            yes_bid = m.get("yes_bid") or 0.0
            yes_ask = m.get("yes_ask") or 0.0
            edge = calculate_edge(p_away, yes_ask, yes_bid)
            edge_pct = edge["edge_pct"]
            action = edge["action"]
            kalshi_str = f"{int(round(yes_bid*100))}¢/{int(round(yes_ask*100))}¢"
        else:
            edge_pct = 0.0
            action = "NO_MARKET"
            kalshi_str = "N/A"

        missing = _missing_count(away_stats) + _missing_count(home_stats)
        conf = _confidence(p_away, missing)

        print(f"\n{away_name} vs {home_name}")
        print(f"Model: {away_name} {p_away*100:.0f}% | Kalshi: {kalshi_str}")
        if action != "NO_MARKET":
            print(f"Edge: {edge_pct:+.0f}% on {away_name} ({action})")
        else:
            print("Edge: N/A (no matching Kalshi market found)")
        print(f"Factors: {_factors_line(away_stats, home_stats)}")
        print(f"Confidence: {conf}")


if __name__ == "__main__":
    asyncio.run(main())
