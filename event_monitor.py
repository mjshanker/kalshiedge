"""event_monitor.py

Sprint 31 — Event monitoring orchestrator.

Coordinates event sources (injury watcher, odds movement detector), persists and
deduplicates EventSignal objects, and exposes helper methods the unified
pipeline can use to:
- adjust model inputs
- boost confidence for edges
- bypass persistence gating for news-driven signals
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Awaitable, Callable, Dict, List, Optional

from event_signals import EventSignal, EventSignalStore, EventType, ImpactLevel
from event_sources.injuries import InjuryMonitor
from event_sources.odds_movement import OddsMovementDetector

logger = logging.getLogger(__name__)


EventCallback = Callable[[EventSignal], Awaitable[None]]


@dataclass
class EventMonitorConfig:
    enabled: bool = True

    enable_injuries: bool = True
    injuries_poll_interval: float = 60.0
    injuries_sports: List[str] = None  # ["nba","nfl"]

    enable_odds_movement: bool = True

    # How long a signal should influence the pipeline
    influence_window: timedelta = timedelta(minutes=15)

    # Bypass persistence when impact >= this
    bypass_min_impact: ImpactLevel = ImpactLevel.HIGH


class EventMonitor:
    def __init__(self, config: Optional[EventMonitorConfig] = None):
        self.config = config or EventMonitorConfig()
        if self.config.injuries_sports is None:
            self.config.injuries_sports = ["nba", "nfl"]

        self.store = EventSignalStore()
        self.odds_detector = OddsMovementDetector()

        self._callbacks: List[EventCallback] = []
        self._stop_event = asyncio.Event()
        self._tasks: List[asyncio.Task] = []

        # In-memory cache of most-recent signals by team for fast lookups
        self._recent: List[EventSignal] = []

    def register_callback(self, cb: EventCallback) -> None:
        self._callbacks.append(cb)

    async def start(self) -> None:
        if not self.config.enabled:
            return
        if self._tasks:
            return

        if self.config.enable_injuries:
            for sport in self.config.injuries_sports or []:
                mon = InjuryMonitor(sport=sport, poll_interval=self.config.injuries_poll_interval)
                self._tasks.append(asyncio.create_task(mon.run(self._on_signals, self._stop_event)))

        logger.info("EventMonitor started")

    async def stop(self) -> None:
        if not self._tasks:
            return
        self._stop_event.set()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        self._stop_event = asyncio.Event()
        logger.info("EventMonitor stopped")

    async def _on_signals(self, signals: List[EventSignal]) -> None:
        for s in signals:
            await self.process_signal(s)

    async def process_signal(self, signal: EventSignal) -> None:
        inserted = self.store.add(signal)
        if not inserted:
            return

        self._recent.append(signal)
        self._prune_recent()

        for cb in list(self._callbacks):
            try:
                await cb(signal)
            except Exception:
                logger.debug("EventMonitor callback failed", exc_info=True)

    def _prune_recent(self) -> None:
        cutoff = datetime.now(UTC) - self.config.influence_window
        keep: List[EventSignal] = []
        for s in self._recent:
            try:
                ts = datetime.fromisoformat(s.ts.replace("Z", "+00:00"))
            except Exception:
                ts = datetime.now(UTC)
            if ts >= cutoff:
                keep.append(s)
        self._recent = keep

    # ------------------------------------------------------------------
    # Helper methods used by unified pipeline
    # ------------------------------------------------------------------

    def get_adjustment_for_team(self, *, sport: str, team: Optional[str]) -> float:
        """Return additive probability adjustment for a team (negative is worse)."""

        sport = (sport or "").lower()
        team_n = (team or "").lower().strip()
        if not team_n:
            return 0.0

        self._prune_recent()

        adj = 0.0
        for s in self._recent:
            if (s.sport or "").lower() != sport:
                continue
            if (s.team or "").lower().strip() != team_n:
                continue

            # Map impact to adjustment size
            base = {
                ImpactLevel.CRITICAL: 0.08,
                ImpactLevel.HIGH: 0.05,
                ImpactLevel.MEDIUM: 0.03,
                ImpactLevel.LOW: 0.01,
            }.get(s.impact_level, 0.01)

            if s.event_type in (EventType.INJURY_OUT, EventType.WEATHER_EXTREME, EventType.LINEUP_CHANGE):
                adj -= base
            elif s.event_type == EventType.INJURY_RETURN:
                adj += base * 0.6

        # keep bounded
        if adj > 0.15:
            adj = 0.15
        if adj < -0.15:
            adj = -0.15
        return float(adj)

    def get_confidence_boost_for_edge(self, *, sport: str, market_id: Optional[str]) -> int:
        """Return integer confidence boost (0..15) when signals suggest urgency."""

        sport = (sport or "").lower()
        mid = (market_id or "").lower().strip()
        if not mid:
            return 0

        self._prune_recent()

        boost = 0
        for s in self._recent:
            if (s.sport or "").lower() not in ("", sport):
                continue
            if (s.market_id or "").lower().strip() != mid:
                continue
            if s.event_type in (EventType.ODDS_MOVEMENT, EventType.VOLUME_SPIKE):
                boost = max(boost, {ImpactLevel.CRITICAL: 15, ImpactLevel.HIGH: 10, ImpactLevel.MEDIUM: 6}.get(s.impact_level, 4))

        return int(boost)

    def should_bypass_persistence(self, *, sport: str, team: Optional[str] = None, market_id: Optional[str] = None) -> bool:
        """True if a recent high-impact signal exists for the team or market."""

        sport = (sport or "").lower()
        team_n = (team or "").lower().strip()
        mid = (market_id or "").lower().strip()

        self._prune_recent()

        level_rank = {ImpactLevel.LOW: 0, ImpactLevel.MEDIUM: 1, ImpactLevel.HIGH: 2, ImpactLevel.CRITICAL: 3}
        min_rank = level_rank.get(self.config.bypass_min_impact, 2)

        for s in self._recent:
            if (s.sport or "").lower() not in ("", sport):
                continue
            if team_n and (s.team or "").lower().strip() != team_n:
                continue
            if mid and (s.market_id or "").lower().strip() != mid:
                continue
            if level_rank.get(s.impact_level, 0) >= min_rank:
                return True

        return False


# -----------------------------------------------------------------------------
# Singleton helpers
# -----------------------------------------------------------------------------


_EVENT_MONITOR: Optional[EventMonitor] = None


def init_event_monitor(*, config: Optional[EventMonitorConfig] = None, on_signal: Optional[EventCallback] = None) -> EventMonitor:
    global _EVENT_MONITOR
    if _EVENT_MONITOR is None:
        _EVENT_MONITOR = EventMonitor(config=config)
        if on_signal is not None:
            _EVENT_MONITOR.register_callback(on_signal)
    else:
        if on_signal is not None:
            _EVENT_MONITOR.register_callback(on_signal)
    return _EVENT_MONITOR


def get_event_monitor() -> Optional[EventMonitor]:
    return _EVENT_MONITOR
