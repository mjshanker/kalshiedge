"""ESPN API client for live sports data.

Includes helpers for:
- NBA (live)
- NFL (live)
- Soccer (live)
- UFC events/fight cards
- College Basketball (CBB) live scoreboard

Notes
-----
This file is a bit of a kitchen sink; main.py uses only a subset depending on
--sport.
"""

import asyncio
import logging
import aiohttp
import math
import re
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

# ESPN endpoints
ESPN_NBA_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_NFL_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"

ESPN_CBB_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard"

ESPN_SOCCER_URLS = {
    "epl": "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard",  # Premier League
    "laliga": "https://site.api.espn.com/apis/site/v2/sports/soccer/esp.1/scoreboard",  # La Liga
    "bundesliga": "https://site.api.espn.com/apis/site/v2/sports/soccer/ger.1/scoreboard",  # Bundesliga
    "seriea": "https://site.api.espn.com/apis/site/v2/sports/soccer/ita.1/scoreboard",  # Serie A
    "ucl": "https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions/scoreboard",  # Champions League
}

ESPN_UFC_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"
ESPN_UFC_EVENT_URL = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/summary?event={event_id}"
ESPN_UFC_ATHLETE_URL = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/athletes/{athlete_id}"


def _safe_float(x, default: Optional[float] = None) -> Optional[float]:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _parse_inch(reach: str) -> Optional[float]:
    try:
        reach = reach.replace("\"", "").strip()
        if not reach:
            return None
        return float(reach)
    except Exception:
        return None


class ESPNClient:
    def __init__(self, timeout: float = 10.0):
        self.timeout = aiohttp.ClientTimeout(total=timeout)

    async def _fetch_with_retry(self, url: str, retries: int = 1) -> Optional[dict]:
        for attempt in range(retries + 1):
            try:
                async with aiohttp.ClientSession(timeout=self.timeout) as session:
                    async with session.get(url) as resp:
                        if resp.status != 200:
                            return None
                        return await resp.json()
            except Exception as e:
                if attempt >= retries:
                    logger.debug(f"ESPN fetch failed {url}: {e}")
                    return None
                await asyncio.sleep(0.5)
        return None

    # -------------------------------------------------------------------------
    # NBA
    # -------------------------------------------------------------------------

    async def fetch_live_nba_games(self) -> list[dict]:
        data = await self._fetch_with_retry(ESPN_NBA_SCOREBOARD_URL)
        if not data:
            return []

        games = []
        for event in data.get("events", []) or []:
            status = (event.get("status") or {}).get("type") or {}
            if status.get("state") != "in":
                continue

            comp = (event.get("competitions") or [{}])[0]
            competitors = comp.get("competitors") or []
            if len(competitors) != 2:
                continue

            home = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away = next((c for c in competitors if c.get("homeAway") == "away"), competitors[-1])

            games.append(
                {
                    "game_id": event.get("id"),
                    "sport": "nba",
                    "game_date": event.get("date"),
                    "home_team": (home.get("team") or {}).get("shortDisplayName"),
                    "away_team": (away.get("team") or {}).get("shortDisplayName"),
                    "home_team_id": str(((home.get("team") or {}).get("id")) or ""),
                    "away_team_id": str(((away.get("team") or {}).get("id")) or ""),
                    "home_score": int(home.get("score") or 0),
                    "away_score": int(away.get("score") or 0),
                    "quarter": status.get("shortDetail") or status.get("detail") or "",
                    "time_remaining": "",
                    "possession": None,
                }
            )

        return games

    # -------------------------------------------------------------------------
    # NFL
    # -------------------------------------------------------------------------

    async def fetch_live_nfl_games(self) -> list[dict]:
        data = await self._fetch_with_retry(ESPN_NFL_SCOREBOARD_URL)
        if not data:
            return []

        games = []
        for event in data.get("events", []) or []:
            status = (event.get("status") or {}).get("type") or {}
            if status.get("state") != "in":
                continue

            comp = (event.get("competitions") or [{}])[0]
            competitors = comp.get("competitors") or []
            if len(competitors) != 2:
                continue

            home = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away = next((c for c in competitors if c.get("homeAway") == "away"), competitors[-1])

            games.append(
                {
                    "game_id": event.get("id"),
                    "sport": "nfl",
                    "game_date": event.get("date"),
                    "home_team": (home.get("team") or {}).get("shortDisplayName"),
                    "away_team": (away.get("team") or {}).get("shortDisplayName"),
                    "home_team_id": str(((home.get("team") or {}).get("id")) or ""),
                    "away_team_id": str(((away.get("team") or {}).get("id")) or ""),
                    "home_score": int(home.get("score") or 0),
                    "away_score": int(away.get("score") or 0),
                    "quarter": status.get("shortDetail") or status.get("detail") or "",
                    "time_remaining": "",
                    "possession": None,
                }
            )

        return games

    # -------------------------------------------------------------------------
    # College Basketball (CBB)
    # -------------------------------------------------------------------------

    async def fetch_live_cbb_games(self) -> list[dict]:
        """Fetch live men's college basketball games from ESPN scoreboard."""
        data = await self._fetch_with_retry(ESPN_CBB_SCOREBOARD_URL)
        if not data:
            return []

        out: list[dict] = []
        for event in data.get("events", []) or []:
            status = (event.get("status") or {}).get("type") or {}
            if status.get("state") != "in":
                continue

            comp = (event.get("competitions") or [{}])[0]
            competitors = comp.get("competitors") or []
            if len(competitors) != 2:
                continue

            home = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away = next((c for c in competitors if c.get("homeAway") == "away"), competitors[-1])

            out.append(
                {
                    "game_id": event.get("id"),
                    "sport": "cbb",
                    "game_date": event.get("date"),
                    "home_team": (home.get("team") or {}).get("shortDisplayName"),
                    "away_team": (away.get("team") or {}).get("shortDisplayName"),
                    "home_team_id": str(((home.get("team") or {}).get("id")) or ""),
                    "away_team_id": str(((away.get("team") or {}).get("id")) or ""),
                    "home_score": int(home.get("score") or 0),
                    "away_score": int(away.get("score") or 0),
                    "neutral": bool(comp.get("neutralSite") or False),
                    # Best-effort clock/period; ESPN structure varies.
                    "quarter": status.get("shortDetail") or status.get("detail") or "",
                    "time_remaining": "",
                    "possession": None,
                }
            )

        return out

    async def get_cbb_games(self) -> list[dict]:
        """Alias for fetch_live_cbb_games()."""
        return await self.fetch_live_cbb_games()

    # -------------------------------------------------------------------------
    # Soccer
    # -------------------------------------------------------------------------

    async def fetch_live_soccer_games(self, leagues: list[str] = None) -> list[dict]:
        """Fetch currently live soccer games from ESPN."""
        if leagues is None:
            leagues = list(ESPN_SOCCER_URLS.keys())

        all_games = []
        for league in leagues:
            url = ESPN_SOCCER_URLS.get(league)
            if not url:
                continue

            data = await self._fetch_with_retry(url)
            if data is None:
                continue

            games = self._parse_live_soccer_games(data, league)
            all_games.extend(games)

        return all_games

    async def get_soccer_games(self, leagues: list[str] = None) -> list[dict]:
        """Alias for fetch_live_soccer_games()."""
        return await self.fetch_live_soccer_games(leagues=leagues)

    def _parse_live_soccer_games(self, data: dict, league: str) -> list[dict]:
        live_games = []

        events = data.get("events", [])
        for event in events:
            status = event.get("status", {})
            status_type = status.get("type", {})
            state = status_type.get("state", "")

            if state not in ("in",):
                description = status_type.get("description", "").lower()
                if "halftime" not in description:
                    continue

            game_data = self._parse_soccer_game(event, status, league)
            if game_data:
                live_games.append(game_data)

        return live_games

    def _parse_soccer_game(self, event: dict, status: dict, league: str) -> Optional[dict]:
        try:
            game_id = event.get("id", "unknown")

            competitions = event.get("competitions", [])
            if not competitions:
                return None

            competition = competitions[0]
            competitors = competition.get("competitors", [])

            home_team = None
            away_team = None
            home_score = 0
            away_score = 0
            home_red_cards = 0
            away_red_cards = 0

            for competitor in competitors:
                team_name = competitor.get("team", {}).get("shortDisplayName", "Unknown")
                score = int(competitor.get("score", 0))
                is_home = competitor.get("homeAway") == "home"

                stats = competitor.get("statistics", [])
                red_cards = 0
                for stat in stats:
                    if stat.get("name") == "redCards":
                        red_cards = int(stat.get("displayValue", 0))
                        break

                if is_home:
                    home_team = team_name
                    home_score = score
                    home_red_cards = red_cards
                else:
                    away_team = team_name
                    away_score = score
                    away_red_cards = red_cards

            # Match time
            status_type = status.get("type", {})
            detail = status_type.get("detail", "")
            minute = 0

            m = re.search(r"(\d+)'", detail)
            if m:
                minute = int(m.group(1))

            return {
                "game_id": game_id,
                "sport": "soccer",
                "home_team": home_team,
                "away_team": away_team,
                "home_score": home_score,
                "away_score": away_score,
                "minute": minute,
                "half": 1 if minute <= 45 else 2,
                "status": "live",
                "league": league,
                "home_red_cards": home_red_cards,
                "away_red_cards": away_red_cards,
            }

        except Exception as e:
            logger.warning(f"Failed to parse soccer game: {e}")
            return None

    # -------------------------------------------------------------------------
    # UFC helpers used by UFCClient and main.py
    # -------------------------------------------------------------------------

    async def get_ufc_events(self) -> list[dict]:
        """Legacy method used by older integrations."""
        data = await self._fetch_with_retry(ESPN_UFC_SCOREBOARD_URL)
        if not data:
            return []
        # Keep structure consistent with UFCClient.fetch_espn_events().
        events_out: list[dict] = []
        for event in data.get("events", []) or []:
            event_id = str(event.get("id", ""))
            event_name = event.get("name") or event.get("shortName") or "UFC"
            date = event.get("date")
            fights: list[dict] = []
            for comp in event.get("competitions", []) or []:
                competitors = comp.get("competitors", []) or []
                if len(competitors) != 2:
                    continue
                c1, c2 = competitors[0], competitors[1]
                a1 = c1.get("athlete", {}) or {}
                a2 = c2.get("athlete", {}) or {}

                away_name = a1.get("displayName") or a1.get("fullName") or a1.get("shortName")
                home_name = a2.get("displayName") or a2.get("fullName") or a2.get("shortName")

                away_id = str(c1.get("id", ""))
                home_id = str(c2.get("id", ""))

                status = comp.get("status", {}) or {}
                state = ((status.get("type", {}) or {}).get("state")) or "unknown"
                fight_id = str(comp.get("id") or comp.get("uid") or "")

                fights.append(
                    {
                        "game_id": fight_id or f"{event_id}:{away_id}:{home_id}",
                        "sport": "ufc",
                        "event_id": event_id,
                        "event_name": event_name,
                        "start_time": date,
                        "state": state,
                        "home_team": home_name,
                        "away_team": away_name,
                        "home_fighter_id": home_id,
                        "away_fighter_id": away_id,
                    }
                )

            events_out.append({"event_id": event_id, "event_name": event_name, "date": date, "fights": fights})

        return events_out

    async def fetch_ufc_athlete(self, athlete_id: str) -> dict:
        url = ESPN_UFC_ATHLETE_URL.format(athlete_id=str(athlete_id))
        data = await self._fetch_with_retry(url)
        if not data:
            return {}

        athlete = data.get("athlete", {}) or {}
        name = athlete.get("displayName") or athlete.get("fullName") or str(athlete_id)
        age = athlete.get("age")
        reach_in = athlete.get("displayReach")
        stance = athlete.get("stance")

        recent_results = []
        events_map = data.get("eventsMap") or {}
        if isinstance(events_map, dict) and events_map:
            fights = sorted(events_map.values(), key=lambda v: v.get("gameDate", ""), reverse=True)
            for f in fights[:5]:
                r = str(f.get("gameResult") or "").strip().upper()
                if r in ("W", "L", "D"):
                    recent_results.append(r)

        # best-effort finish rate
        finish_wins = 0
        total_wins = 0
        for r in recent_results:
            if r == "W":
                total_wins += 1
                finish_wins += 1

        recent_finish_rate = (finish_wins / total_wins) if total_wins > 0 else None

        return {
            "athlete_id": str(athlete_id),
            "name": name,
            "age": int(age) if age is not None else None,
            "reach_in": _safe_float(_parse_inch(reach_in), None),
            "stance": stance,
            "recent_results": recent_results,
            "recent_finish_rate": _safe_float(recent_finish_rate),
        }
