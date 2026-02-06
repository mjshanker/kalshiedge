"""event_sources/injuries.py

Sprint 31 — ESPN injury feed watcher.

This module intentionally keeps parsing defensive; ESPN schemas change.
The monitor emits EventSignal objects when player injury status changes.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import aiohttp

from event_signals import EventSignal, EventType, score_event_impact

logger = logging.getLogger(__name__)


ESPN_INJURIES_URLS = {
    "nba": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries",
    "nfl": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries",
}


def _norm_status(s: str) -> str:
    s = (s or "").strip().lower()
    if not s:
        return ""
    if "out" == s:
        return "Out"
    if "doubt" in s:
        return "Doubtful"
    if "question" in s:
        return "Questionable"
    if "prob" in s:
        return "Probable"
    if "active" in s:
        return "Active"
    # ESPN sometimes provides e.g. "Day-To-Day"; treat as questionable.
    if "day" in s:
        return "Questionable"
    return s.title()


def _event_type_from_transition(prev: str, cur: str) -> Optional[EventType]:
    prev_n = _norm_status(prev)
    cur_n = _norm_status(cur)
    if not cur_n or prev_n == cur_n:
        return None

    if cur_n == "Out":
        return EventType.INJURY_OUT
    if prev_n == "Out" and cur_n != "Out":
        return EventType.INJURY_RETURN
    if cur_n in ("Questionable", "Doubtful"):
        return EventType.INJURY_QUESTIONABLE
    return None


def _parse_league_injuries(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse ESPN league injuries endpoint into flat list.

    Output items:
      {player_name, player_id, team, team_id, status, reason}
    """

    out: List[Dict[str, Any]] = []

    try:
        sports = data.get("sports") or []
        leagues = (sports[0].get("leagues") or []) if sports else []
        teams = (leagues[0].get("teams") or []) if leagues else []
    except Exception:
        teams = []

    for t in teams or []:
        team = (t.get("team") or {})
        team_name = team.get("abbreviation") or team.get("shortDisplayName") or team.get("displayName")
        team_id = team.get("id")
        injuries = (t.get("injuries") or [])

        for inj in injuries:
            ath = (inj.get("athlete") or {})
            status = (inj.get("status") or {}).get("name") or (inj.get("status") or {}).get("type")
            reason = inj.get("details") or inj.get("description") or ""
            out.append(
                {
                    "player_name": ath.get("displayName") or ath.get("fullName") or "",
                    "player_id": str(ath.get("id") or "") or None,
                    "team": str(team_name or "") or None,
                    "team_id": str(team_id or "") or None,
                    "status": _norm_status(str(status or "")),
                    "reason": str(reason or ""),
                }
            )

    return out


FetchFn = Callable[[str], Awaitable[Optional[Dict[str, Any]]]]


@dataclass
class InjuryMonitor:
    sport: str = "nba"
    poll_interval: float = 60.0
    fetch_fn: Optional[FetchFn] = None

    def __post_init__(self) -> None:
        self.sport = (self.sport or "").lower()
        self._prev_status: Dict[str, str] = {}
        self._session_timeout = aiohttp.ClientTimeout(total=12)

    async def _fetch_json(self, url: str) -> Optional[Dict[str, Any]]:
        if self.fetch_fn is not None:
            return await self.fetch_fn(url)

        try:
            async with aiohttp.ClientSession(timeout=self._session_timeout) as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        return None
                    return await resp.json()
        except Exception:
            logger.debug(f"injury fetch failed {url}", exc_info=True)
            return None

    async def poll_once(self) -> List[EventSignal]:
        url = ESPN_INJURIES_URLS.get(self.sport)
        if not url:
            return []

        data = await self._fetch_json(url)
        if not data:
            return []

        items = _parse_league_injuries(data)
        signals: List[EventSignal] = []

        for it in items:
            player_name = str(it.get("player_name") or "").strip()
            if not player_name:
                continue

            player_id = it.get("player_id")
            team = it.get("team")
            cur = _norm_status(str(it.get("status") or ""))

            # key prefers player_id, falls back to name+team
            key = f"{self.sport}|{player_id or player_name.lower()}|{(team or '').lower()}"
            prev = self._prev_status.get(key, "")

            et = _event_type_from_transition(prev, cur)
            if et is None:
                self._prev_status[key] = cur
                continue

            score, level = score_event_impact(sport=self.sport, event_type=et, player_name=player_name)
            headline = f"{player_name} ({team}) status: {cur}" if team else f"{player_name} status: {cur}"
            if et == EventType.INJURY_OUT:
                headline = f"{player_name} ({team}) ruled OUT" if team else f"{player_name} ruled OUT"
            elif et == EventType.INJURY_RETURN:
                headline = f"{player_name} ({team}) returns" if team else f"{player_name} returns"
            elif et == EventType.INJURY_QUESTIONABLE:
                headline = f"{player_name} ({team}) questionable" if team else f"{player_name} questionable"

            signals.append(
                EventSignal(
                    sport=self.sport,
                    event_type=et,
                    impact_level=level,
                    team=team,
                    player_name=player_name,
                    player_id=player_id,
                    headline=headline,
                    description=str(it.get("reason") or ""),
                    source="espn",
                    url=url,
                    metadata={"prev_status": prev, "current_status": cur},
                    raw=it,
                    impact_score=score,
                )
            )

            self._prev_status[key] = cur

        return signals

    async def run(self, on_signals: Callable[[List[EventSignal]], Awaitable[None]], stop_event: asyncio.Event) -> None:
        """Background poll loop."""

        while not stop_event.is_set():
            try:
                sigs = await self.poll_once()
                if sigs:
                    await on_signals(sigs)
            except Exception:
                logger.debug("InjuryMonitor loop error", exc_info=True)

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=float(self.poll_interval))
            except asyncio.TimeoutError:
                pass
