"""Injury tracking utilities.

Sprint 22 module: injury_tracker.py

Implements:
- InjuryReport dataclass
- InjuryTracker._fetch_nba_injuries() (ESPN global NBA injuries endpoint)
- InjuryTracker.get_injury_impact() => aggregated points-out + uncertainty + lists

Notes
-----
- ESPN schemas change; parsing is defensive.
- impact_points is a coarse heuristic (star map + defaults).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import aiohttp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InjuryReport:
    player_name: str
    team_id: str
    status: str  # Out, Doubtful, Questionable, Probable
    reason: str
    impact_points: float


class InjuryTracker:
    # Expand over time; this is intentionally small and editable.
    STAR_PLAYER_IMPACT: dict[str, float] = {
        "Nikola Jokic": 8.0,
        "Luka Doncic": 7.5,
        "Giannis Antetokounmpo": 7.5,
        "Joel Embiid": 7.0,
        "Jayson Tatum": 6.5,
        "Shai Gilgeous-Alexander": 6.5,
        "Stephen Curry": 6.0,
        "LeBron James": 6.0,
        "Kevin Durant": 6.0,
        "Anthony Davis": 5.5,
    }

    DEFAULT_STARTER_IMPACT: float = 2.0
    DEFAULT_ROTATION_IMPACT: float = 0.5

    NBA_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"

    def __init__(
        self,
        timeout: float = 10.0,
        cache_ttl: timedelta = timedelta(minutes=20),
        cache_dir: str | Path = Path("data") / "cache" / "injury_tracker",
    ):
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.cache_ttl = cache_ttl
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    async def get_injury_impact(self, team_id: str | int, sport: str) -> dict:
        """Aggregate injury impact for a team.

        Returns dict:
          total_points_out, uncertainty_points, confirmed_out, questionable

        Interpretation:
          - total_points_out counts CONFIRMED outs only.
          - uncertainty_points counts expected missing points from Questionable/Doubtful.
        """

        team_id = str(team_id)
        sport = (sport or "").lower()

        reports: list[InjuryReport] = []
        if sport == "nba":
            all_reports = await self._fetch_nba_injuries()
            reports = [r for r in all_reports if str(r.team_id) == team_id]
        else:
            # Fallback: try team endpoint. (Kept for compatibility)
            reports = await self.get_team_injuries(team_id=team_id, sport=sport)

        total_out = 0.0
        uncertainty = 0.0
        confirmed_out: list[str] = []
        questionable: list[str] = []

        for r in reports:
            impact = float(r.impact_points or 0.0)
            if r.status == "Out":
                total_out += impact
                confirmed_out.append(r.player_name)
            elif r.status == "Doubtful":
                uncertainty += impact * 0.75
                questionable.append(r.player_name)
            elif r.status == "Questionable":
                uncertainty += impact * 0.50
                questionable.append(r.player_name)
            else:
                # Probable => ignore for impact, but still informative via flags elsewhere if needed.
                pass

        return {
            "total_points_out": float(total_out),
            "uncertainty_points": float(uncertainty),
            "confirmed_out": confirmed_out,
            "questionable": questionable,
        }

    async def _fetch_nba_injuries(self) -> list[InjuryReport]:
        """Fetch league-wide NBA injuries from ESPN.

        Caches to disk for `cache_ttl`.
        """

        disk_path = self.cache_dir / "nba_injuries.json"
        cached = _read_cache(disk_path)
        if cached is not None and (datetime.now(UTC) - cached[0]) < self.cache_ttl:
            return _parse_cached_reports(cached[1])

        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(self.NBA_INJURIES_URL) as resp:
                    if resp.status != 200:
                        return []
                    data = await resp.json()
        except Exception:
            logger.debug("ESPN NBA injuries fetch failed", exc_info=True)
            return []

        reports = _parse_espn_league_injuries(data)

        try:
            disk_path.write_text(
                json.dumps(
                    {
                        "created_at": datetime.now(UTC).isoformat(),
                        "reports": [r.__dict__ for r in reports],
                    }
                )
            )
        except Exception:
            logger.debug("Failed writing injuries cache", exc_info=True)

        return reports

    async def get_team_injuries(self, team_id: str | int, sport: str) -> list[InjuryReport]:
        """Fallback: fetch injuries from ESPN team endpoint."""

        team_id = str(team_id)

        cache_key = f"{sport}:{team_id}"
        disk_path = self.cache_dir / f"injuries_{sport}_{team_id}.json"

        cached = _read_cache(disk_path)
        if cached is not None and (datetime.now(UTC) - cached[0]) < self.cache_ttl:
            return _parse_cached_reports(cached[1])

        url = _team_injuries_url(team_id=team_id, sport=sport)
        if not url:
            return []

        data: Optional[dict[str, Any]] = None
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        return []
                    data = await resp.json()
        except Exception:
            logger.debug("ESPN injuries fetch failed", exc_info=True)
            return []

        reports = _parse_espn_team_injuries(team_id=team_id, data=data or {}, impact_map=self.STAR_PLAYER_IMPACT)

        try:
            disk_path.write_text(
                json.dumps(
                    {
                        "created_at": datetime.now(UTC).isoformat(),
                        "reports": [r.__dict__ for r in reports],
                    }
                )
            )
        except Exception:
            logger.debug("Failed writing injuries cache", exc_info=True)

        return reports

    def _impact_for_player(self, player_name: str) -> float:
        if player_name in self.STAR_PLAYER_IMPACT:
            return float(self.STAR_PLAYER_IMPACT[player_name])
        # Default to starter-level impact; future: infer starter/rotation from depth charts.
        return float(self.DEFAULT_STARTER_IMPACT)


# -----------------------------------------------------------------------------
# Parsing helpers
# -----------------------------------------------------------------------------


def _parse_espn_league_injuries(data: dict[str, Any]) -> list[InjuryReport]:
    # ESPN league injuries endpoint structure typically:
    # data['sports'][0]['leagues'][0]['teams'][i]['team'] ...
    #   ['injuries'] list with athlete + status

    out: list[InjuryReport] = []
    teams = []
    try:
        sports = data.get("sports") or []
        leagues = (sports[0].get("leagues") or []) if sports else []
        teams = (leagues[0].get("teams") or []) if leagues else []
    except Exception:
        teams = []

    for t in teams or []:
        team = t.get("team") or {}
        team_id = str(team.get("id") or "")
        injuries = t.get("injuries") or team.get("injuries") or []
        for item in injuries or []:
            athlete = item.get("athlete") or {}
            name = athlete.get("displayName") or athlete.get("fullName") or item.get("name") or ""
            status_raw = (item.get("status") or item.get("type") or "").strip()
            reason = (item.get("description") or item.get("details") or item.get("comment") or "").strip()

            status = _normalize_status(status_raw)
            impact = InjuryTracker.STAR_PLAYER_IMPACT.get(str(name), InjuryTracker.DEFAULT_STARTER_IMPACT)

            out.append(
                InjuryReport(
                    player_name=str(name),
                    team_id=team_id,
                    status=status,
                    reason=str(reason),
                    impact_points=float(impact),
                )
            )

    return out


def _parse_espn_team_injuries(team_id: str, data: dict[str, Any], impact_map: dict[str, float]) -> list[InjuryReport]:
    injuries = None
    if isinstance(data.get("team"), dict) and isinstance(data["team"].get("injuries"), list):
        injuries = data["team"]["injuries"]
    elif isinstance(data.get("injuries"), list):
        injuries = data["injuries"]
    else:
        injuries = []

    out: list[InjuryReport] = []
    for item in injuries or []:
        athlete = item.get("athlete") or {}
        name = athlete.get("displayName") or athlete.get("fullName") or item.get("name") or ""
        status_raw = (item.get("status") or item.get("type") or "").strip()
        reason = (item.get("description") or item.get("details") or item.get("comment") or "").strip()

        status = _normalize_status(status_raw)
        impact = impact_map.get(str(name), InjuryTracker.DEFAULT_STARTER_IMPACT)

        out.append(
            InjuryReport(
                player_name=str(name),
                team_id=str(team_id),
                status=status,
                reason=str(reason),
                impact_points=float(impact),
            )
        )

    return out


def _normalize_status(s: str) -> str:
    s_low = (s or "").lower()
    if "out" in s_low or "inactive" in s_low:
        return "Out"
    if "doubt" in s_low:
        return "Doubtful"
    if "question" in s_low or "gtd" in s_low:
        return "Questionable"
    if "prob" in s_low:
        return "Probable"
    return "Questionable"


def _team_injuries_url(team_id: str, sport: str) -> Optional[str]:
    sport = (sport or "").lower()
    if sport == "nba":
        return f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}?enable=injuries"
    if sport == "nfl":
        return f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{team_id}?enable=injuries"
    if sport == "cbb":
        return f"https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/teams/{team_id}?enable=injuries"
    return None


def _read_cache(path: Path) -> Optional[tuple[datetime, dict[str, Any]]]:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text())
        created = datetime.fromisoformat(raw["created_at"])
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        return created, raw
    except Exception:
        return None


def _parse_cached_reports(raw: dict[str, Any]) -> list[InjuryReport]:
    reports = raw.get("reports") or []
    out: list[InjuryReport] = []
    for r in reports:
        try:
            out.append(
                InjuryReport(
                    player_name=str(r.get("player_name") or ""),
                    team_id=str(r.get("team_id") or ""),
                    status=str(r.get("status") or "Questionable"),
                    reason=str(r.get("reason") or ""),
                    impact_points=float(r.get("impact_points") or 0.0),
                )
            )
        except Exception:
            continue
    return out
