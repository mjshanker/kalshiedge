"""Rest & travel context utilities.

Implements the Sprint 22 RestTracker contract.

Contract
--------
class RestTracker:
  async def get_team_rest(team_id, game_date, sport) -> dict:
    returns days_rest, is_back_to_back, games_in_last_7_days, travel_miles, timezone_shift

Notes
-----
- ESPN schemas are not guaranteed stable; parsing is defensive.
- Travel/timezone shift are derived from schedule data when possible.
- When inference fails, travel_miles/timezone_shift fall back to 0.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import aiohttp

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Locations
# -----------------------------------------------------------------------------

# Keys are ESPN team IDs as strings. tz is approximate UTC offset (winter time).
# This table can be expanded; used for travel/timezone heuristics.
NBA_TEAM_LOCATIONS: dict[str, dict[str, Any]] = {
    # East
    "1": {"name": "Atlanta Hawks", "lat": 33.7573, "lon": -84.3963, "tz": -5},
    "2": {"name": "Boston Celtics", "lat": 42.3662, "lon": -71.0621, "tz": -5},
    "17": {"name": "Miami Heat", "lat": 25.7814, "lon": -80.1870, "tz": -5},
    "18": {"name": "New York Knicks", "lat": 40.7505, "lon": -73.9934, "tz": -5},
    # West
    "9": {"name": "Golden State Warriors", "lat": 37.7680, "lon": -122.3877, "tz": -8},
    "12": {"name": "Los Angeles Clippers", "lat": 34.0430, "lon": -118.2673, "tz": -8},
    "13": {"name": "Los Angeles Lakers", "lat": 34.0430, "lon": -118.2673, "tz": -8},
    "22": {"name": "Phoenix Suns", "lat": 33.4457, "lon": -112.0712, "tz": -7},
    # Central
    "4": {"name": "Chicago Bulls", "lat": 41.8807, "lon": -87.6742, "tz": -6},
    "6": {"name": "Dallas Mavericks", "lat": 32.7905, "lon": -96.8103, "tz": -6},
    "7": {"name": "Denver Nuggets", "lat": 39.7487, "lon": -105.0077, "tz": -7},
}


def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)

    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    km = r_km * c
    return km * 0.621371


def calculate_travel_miles(prev_lat: float, prev_lon: float, cur_lat: float, cur_lon: float) -> float:
    return _haversine_miles(prev_lat, prev_lon, cur_lat, cur_lon)


def calculate_timezone_shift(prev_tz: int, cur_tz: int) -> int:
    try:
        return int(cur_tz) - int(prev_tz)
    except Exception:
        return 0


# -----------------------------------------------------------------------------
# RestTracker
# -----------------------------------------------------------------------------


@dataclass
class _CacheEntry:
    created_at: datetime
    payload: Any


class RestTracker:
    def __init__(
        self,
        timeout: float = 10.0,
        cache_ttl: timedelta = timedelta(hours=6),
        cache_dir: str | Path = Path("data") / "cache" / "rest_tracker",
    ):
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.cache_ttl = cache_ttl
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem_cache: dict[str, _CacheEntry] = {}

    async def get_team_rest(self, team_id, game_date, sport) -> dict:
        """Return rest/travel features for the game on/near `game_date`.

        Returns keys:
          days_rest, is_back_to_back, games_in_last_7_days, travel_miles, timezone_shift
        """

        team_id = str(team_id)
        game_dt = _coerce_datetime(game_date)

        entries = await self._get_team_schedule_entries(team_id, sport)
        # Sort by datetime
        entries = sorted(entries, key=lambda e: e.get("dt") or datetime.min.replace(tzinfo=UTC))

        # Identify the target game (closest event within +/- 1 day).
        target = _find_target_game(entries, game_dt)

        past = [e for e in entries if (e.get("dt") and e["dt"] < (target.get("dt") if target else game_dt))]
        past.sort(key=lambda e: e["dt"])

        days_rest = 7
        is_b2b = False
        games_in_last_7_days = 0

        if past:
            last_game_dt = past[-1]["dt"]
            delta_days = ((target.get("dt") if target else game_dt).date() - last_game_dt.date()).days
            days_rest = max(0, delta_days - 1)
            is_b2b = delta_days == 1
            games_in_last_7_days = sum(
                1 for e in past if ((target.get("dt") if target else game_dt) - e["dt"]) <= timedelta(days=7)
            )

        travel_miles = 0.0
        timezone_shift = 0

        if target and past:
            prev_loc_team = _location_team_id_for_entry(team_id, past[-1])
            cur_loc_team = _location_team_id_for_entry(team_id, target)
            travel_miles, timezone_shift = _travel_and_tz(prev_loc_team, cur_loc_team, sport)

        return {
            "days_rest": int(days_rest),
            "is_back_to_back": bool(is_b2b),
            "games_in_last_7_days": int(games_in_last_7_days),
            "travel_miles": float(travel_miles),
            "timezone_shift": int(timezone_shift),
        }

    async def _get_team_schedule(self, team_id, sport) -> list[datetime]:
        """Spec-required method: returns a list of datetimes only."""

        entries = await self._get_team_schedule_entries(str(team_id), sport)
        return [e["dt"] for e in entries if e.get("dt")]

    async def _get_team_schedule_entries(self, team_id: str, sport: str) -> list[dict[str, Any]]:
        cache_key = f"{sport}:{team_id}"
        cached = self._mem_cache.get(cache_key)
        if cached and (datetime.now(UTC) - cached.created_at) < self.cache_ttl:
            return list(cached.payload)

        disk_path = self.cache_dir / f"schedule_{sport}_{team_id}.json"
        if disk_path.exists():
            try:
                raw = json.loads(disk_path.read_text())
                created_at = datetime.fromisoformat(raw["created_at"])
                if created_at.tzinfo is None:
                    created_at = created_at.replace(tzinfo=UTC)
                if (datetime.now(UTC) - created_at) < self.cache_ttl:
                    payload = raw.get("entries") or []
                    # rehydrate dt
                    for e in payload:
                        e["dt"] = _coerce_datetime(e.get("dt"))
                    self._mem_cache[cache_key] = _CacheEntry(created_at=created_at, payload=payload)
                    return list(payload)
            except Exception:
                pass

        entries = await self._fetch_schedule_entries_from_espn(team_id=team_id, sport=sport)
        created_at = datetime.now(UTC)
        self._mem_cache[cache_key] = _CacheEntry(created_at=created_at, payload=entries)

        try:
            disk_path.write_text(
                json.dumps(
                    {
                        "created_at": created_at.isoformat(),
                        "entries": [
                            {
                                **{k: v for k, v in e.items() if k != "dt"},
                                "dt": (e.get("dt").isoformat() if e.get("dt") else None),
                            }
                            for e in entries
                        ],
                    }
                )
            )
        except Exception:
            logger.debug("Failed to write rest cache", exc_info=True)

        return list(entries)

    async def _fetch_schedule_entries_from_espn(self, team_id: str, sport: str) -> list[dict[str, Any]]:
        url = _schedule_url(team_id=team_id, sport=sport)
        if not url:
            return []

        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        return []
                    data = await resp.json()
        except Exception:
            logger.debug("ESPN schedule fetch failed", exc_info=True)
            return []

        events = data.get("events") or []
        out: list[dict[str, Any]] = []
        for ev in events:
            dt_raw = ev.get("date") or ev.get("startDate")
            if not dt_raw:
                continue
            try:
                dt = _coerce_datetime(dt_raw)
            except Exception:
                continue

            # Try to extract opponent/homeAway from competitions.
            home_id = None
            away_id = None
            try:
                comps = (ev.get("competitions") or [])
                comp0 = comps[0] if comps else {}
                competitors = comp0.get("competitors") or []
                for c in competitors:
                    t = c.get("team") or {}
                    if c.get("homeAway") == "home":
                        home_id = str(t.get("id") or "")
                    elif c.get("homeAway") == "away":
                        away_id = str(t.get("id") or "")
            except Exception:
                pass

            out.append({"dt": dt, "home_team_id": home_id, "away_team_id": away_id})

        return out


# -----------------------------------------------------------------------------
# Internal helpers
# -----------------------------------------------------------------------------


def _find_target_game(entries: list[dict[str, Any]], game_dt: datetime) -> Optional[dict[str, Any]]:
    if not entries:
        return None

    # Find closest by absolute time delta, but prefer same calendar day.
    same_day = [e for e in entries if e.get("dt") and e["dt"].date() == game_dt.date()]
    if same_day:
        # If multiple, pick earliest.
        return sorted(same_day, key=lambda e: e["dt"])[0]

    # Otherwise, choose closest within 36 hours.
    best = None
    best_abs = None
    for e in entries:
        dt = e.get("dt")
        if not dt:
            continue
        d = abs((dt - game_dt).total_seconds())
        if best_abs is None or d < best_abs:
            best_abs = d
            best = e
    if best_abs is not None and best_abs <= 36 * 3600:
        return best
    return None


def _location_team_id_for_entry(team_id: str, entry: dict[str, Any]) -> Optional[str]:
    """Return the home-team id for that scheduled event.

    We assume venue city aligns with the *home* team arena.
    """

    home_id = entry.get("home_team_id")
    away_id = entry.get("away_team_id")
    if not home_id:
        return None
    # If we are home or away, venue is home_id.
    return str(home_id)


def _travel_and_tz(prev_loc_team_id: Optional[str], cur_loc_team_id: Optional[str], sport: str) -> tuple[float, int]:
    if sport.lower() != "nba":
        return 0.0, 0

    if not prev_loc_team_id or not cur_loc_team_id:
        return 0.0, 0

    prev = NBA_TEAM_LOCATIONS.get(str(prev_loc_team_id))
    cur = NBA_TEAM_LOCATIONS.get(str(cur_loc_team_id))
    if not prev or not cur:
        return 0.0, 0

    miles = calculate_travel_miles(prev["lat"], prev["lon"], cur["lat"], cur["lon"])
    tz_shift = calculate_timezone_shift(int(prev.get("tz", 0)), int(cur.get("tz", 0)))
    return float(miles), int(tz_shift)


def _coerce_datetime(x: Any) -> datetime:
    if isinstance(x, datetime):
        dt = x
    else:
        s = str(x)
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _schedule_url(team_id: str, sport: str) -> Optional[str]:
    sport = (sport or "").lower()
    if sport == "nba":
        return f"https://site.web.api.espn.com/apis/v2/sports/basketball/nba/teams/{team_id}/schedule"
    if sport == "nfl":
        return f"https://site.web.api.espn.com/apis/v2/sports/football/nfl/teams/{team_id}/schedule"
    if sport == "cbb":
        return f"https://site.web.api.espn.com/apis/v2/sports/basketball/mens-college-basketball/teams/{team_id}/schedule"
    return None
