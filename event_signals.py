"""event_signals.py

Sprint 31 — Event Monitoring Agent

Defines a lightweight event-signal schema used to inject "news" / market-moving
information (injuries, odds moves, etc.) into the unified pipeline.

Design goals:
- Minimal dependencies
- Deterministic impact scoring for tests
- Persistence + deduplication to avoid repeated alerts on the same news
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


class EventType(str, Enum):
    INJURY_OUT = "INJURY_OUT"
    INJURY_QUESTIONABLE = "INJURY_QUESTIONABLE"
    INJURY_RETURN = "INJURY_RETURN"
    WEATHER_EXTREME = "WEATHER_EXTREME"
    LINEUP_CHANGE = "LINEUP_CHANGE"
    ODDS_MOVEMENT = "ODDS_MOVEMENT"
    VOLUME_SPIKE = "VOLUME_SPIKE"


class ImpactLevel(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass
class EventSignal:
    """Canonical event signal passed into the unified pipeline."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    ts: str = field(default_factory=lambda: datetime.now(UTC).replace(microsecond=0).isoformat())

    # Classification
    sport: str = ""  # nba, nfl, ...
    event_type: EventType = EventType.ODDS_MOVEMENT
    impact_level: ImpactLevel = ImpactLevel.LOW

    # Entities
    team: Optional[str] = None
    opponent: Optional[str] = None
    player_name: Optional[str] = None
    player_id: Optional[str] = None

    # Market linkage (optional)
    market_id: Optional[str] = None

    # Human readable
    headline: str = ""
    description: str = ""

    # Source + payload
    source: str = ""  # e.g. espn, kalshi, polymarket
    url: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw: Optional[Dict[str, Any]] = None

    # Scoring
    impact_score: float = 0.0

    def dedup_key(self) -> str:
        """A stable key used for deduplication."""

        parts = [
            (self.sport or "").lower(),
            str(self.event_type.value),
            (self.team or "").lower(),
            (self.player_id or "").lower(),
            (self.player_name or "").lower(),
            (self.market_id or "").lower(),
        ]
        return "|".join(parts)


# -----------------------------------------------------------------------------
# Player importance maps
# -----------------------------------------------------------------------------

# Values are multipliers.
NBA_STARS: Dict[str, float] = {
    "Nikola Jokic": 1.55,
    "Luka Doncic": 1.50,
    "Giannis Antetokounmpo": 1.50,
    "Joel Embiid": 1.45,
    "Jayson Tatum": 1.35,
    "Shai Gilgeous-Alexander": 1.35,
    "Stephen Curry": 1.30,
    "LeBron James": 1.30,
    "Kevin Durant": 1.30,
    "Anthony Davis": 1.25,
}

NFL_QBS: Dict[str, float] = {
    "Patrick Mahomes": 1.60,
    "Josh Allen": 1.55,
    "Joe Burrow": 1.50,
    "Lamar Jackson": 1.50,
    "Justin Herbert": 1.45,
    "Jalen Hurts": 1.45,
    "Dak Prescott": 1.35,
    "Tua Tagovailoa": 1.35,
    "Aaron Rodgers": 1.35,
}


def get_player_importance(*, sport: str, player_name: Optional[str]) -> float:
    sport = (sport or "").lower()
    name = (player_name or "").strip()
    if not name:
        return 1.0

    if sport == "nba":
        return float(NBA_STARS.get(name, 1.0))
    if sport == "nfl":
        return float(NFL_QBS.get(name, 1.0))

    return 1.0


# -----------------------------------------------------------------------------
# Impact scoring
# -----------------------------------------------------------------------------

# Base scores by (sport,event_type). Player importance multiplies this base.
IMPACT_MATRIX: Dict[str, Dict[EventType, float]] = {
    "nba": {
        EventType.INJURY_OUT: 0.90,
        EventType.INJURY_QUESTIONABLE: 0.50,
        EventType.INJURY_RETURN: 0.65,
        EventType.ODDS_MOVEMENT: 0.60,
        EventType.VOLUME_SPIKE: 0.45,
        EventType.LINEUP_CHANGE: 0.55,
        EventType.WEATHER_EXTREME: 0.10,
    },
    "nfl": {
        EventType.INJURY_OUT: 0.95,
        EventType.INJURY_QUESTIONABLE: 0.55,
        EventType.INJURY_RETURN: 0.65,
        EventType.ODDS_MOVEMENT: 0.65,
        EventType.VOLUME_SPIKE: 0.50,
        EventType.WEATHER_EXTREME: 0.75,
        EventType.LINEUP_CHANGE: 0.60,
    },
    "default": {
        EventType.ODDS_MOVEMENT: 0.60,
        EventType.VOLUME_SPIKE: 0.50,
        EventType.INJURY_OUT: 0.80,
        EventType.INJURY_QUESTIONABLE: 0.45,
        EventType.INJURY_RETURN: 0.55,
        EventType.LINEUP_CHANGE: 0.50,
        EventType.WEATHER_EXTREME: 0.60,
    },
}


def _impact_level_from_score(score: float) -> ImpactLevel:
    if score >= 1.30:
        return ImpactLevel.CRITICAL
    if score >= 1.00:
        return ImpactLevel.HIGH
    if score >= 0.70:
        return ImpactLevel.MEDIUM
    return ImpactLevel.LOW


def score_event_impact(
    *,
    sport: str,
    event_type: EventType,
    player_name: Optional[str] = None,
    importance: Optional[float] = None,
) -> Tuple[float, ImpactLevel]:
    """Return (impact_score, impact_level).

    Score is a normalized number where ~1.0 means "high".
    """

    sport_n = (sport or "").lower() or "default"
    base = float(
        (IMPACT_MATRIX.get(sport_n) or IMPACT_MATRIX["default"]).get(
            event_type, IMPACT_MATRIX["default"].get(event_type, 0.5)
        )
    )

    imp = float(importance) if importance is not None else get_player_importance(sport=sport_n, player_name=player_name)
    score = base * max(0.5, imp)
    return float(score), _impact_level_from_score(score)


# -----------------------------------------------------------------------------
# Store: persistence + dedup
# -----------------------------------------------------------------------------


class EventSignalStore:
    """Disk-backed store (JSON) with basic deduplication."""

    def __init__(
        self,
        *,
        path: str | Path = Path("data") / "cache" / "event_signals" / "signals.json",
        dedup_ttl: timedelta = timedelta(minutes=30),
        max_records: int = 2000,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.dedup_ttl = dedup_ttl
        self.max_records = int(max_records)

        self._signals: list[EventSignal] = []
        self._last_seen: Dict[str, float] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text())
            items = payload.get("signals") or []
            self._signals = [self._from_dict(d) for d in items]

            # rebuild last_seen
            self._last_seen = {}
            for s in self._signals:
                self._last_seen[s.dedup_key()] = self._ts_to_epoch(s.ts)
        except Exception:
            # Corrupt cache => reset
            self._signals = []
            self._last_seen = {}

    def save(self) -> None:
        try:
            payload = {"signals": [asdict(s) for s in self._signals[-self.max_records :]]}
            self.path.write_text(json.dumps(payload, indent=2))
        except Exception:
            pass

    def list_signals(self) -> list[EventSignal]:
        return list(self._signals)

    def add(self, signal: EventSignal) -> bool:
        """Add signal if not a dup in the TTL window.

        Returns True if inserted.
        """

        now = datetime.now(UTC).timestamp()
        key = signal.dedup_key()
        last = self._last_seen.get(key)
        if last is not None and (now - float(last)) < self.dedup_ttl.total_seconds():
            return False

        self._signals.append(signal)
        self._last_seen[key] = now

        # bound memory + persist
        if len(self._signals) > self.max_records:
            self._signals = self._signals[-self.max_records :]

        self.save()
        return True

    @staticmethod
    def _ts_to_epoch(ts: str) -> float:
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
        except Exception:
            return datetime.now(UTC).timestamp()

    @staticmethod
    def _from_dict(d: Dict[str, Any]) -> EventSignal:
        # Enums stored as their values
        et = d.get("event_type")
        il = d.get("impact_level")
        try:
            event_type = EventType(et) if et is not None else EventType.ODDS_MOVEMENT
        except Exception:
            event_type = EventType.ODDS_MOVEMENT
        try:
            impact_level = ImpactLevel(il) if il is not None else ImpactLevel.LOW
        except Exception:
            impact_level = ImpactLevel.LOW

        return EventSignal(
            id=str(d.get("id") or str(uuid.uuid4())),
            ts=str(d.get("ts") or datetime.now(UTC).isoformat()),
            sport=str(d.get("sport") or ""),
            event_type=event_type,
            impact_level=impact_level,
            team=d.get("team"),
            opponent=d.get("opponent"),
            player_name=d.get("player_name"),
            player_id=d.get("player_id"),
            market_id=d.get("market_id"),
            headline=str(d.get("headline") or ""),
            description=str(d.get("description") or ""),
            source=str(d.get("source") or ""),
            url=d.get("url"),
            metadata=dict(d.get("metadata") or {}),
            raw=d.get("raw"),
            impact_score=float(d.get("impact_score") or 0.0),
        )
