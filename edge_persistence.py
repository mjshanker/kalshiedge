"""edge_persistence.py

Sprint 27: Time-decay edge tracking.

We only alert on edges that persist for a minimum time and number of re-checks,
unless the edge is large enough to fast-track.

Key rules:
- Default: edge must persist >= min_persistence_seconds AND have >= min_checks.
- If price moves by more than price_stability_threshold during tracking -> discard.
- If edge_pct >= fast_track_edge_pct -> immediate approval (still subject to cooldown elsewhere).
- Records older than 24h are cleared.

Note: price stability is evaluated using the absolute change in "entry" price
(typically the ask for the side we would buy) relative to the first-seen price.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Dict, Iterable, List, Optional, Tuple


class EdgeStatus(str, Enum):
    TRACKING = "TRACKING"
    APPROVED = "APPROVED"
    DISCARDED = "DISCARDED"


@dataclass
class EdgeRecord:
    game_id: str
    sport: str
    edge_pct: float
    first_seen: datetime
    last_seen: datetime
    check_count: int
    price_stable: bool
    alerted: bool


@dataclass
class PersistenceConfig:
    min_persistence_seconds: int = 120
    max: int = 600
    recheck_interval: int = 30
    price_stability_threshold: float = 0.02
    min_checks: int = 3
    fast_track_edge_pct: float = 15.0


class EdgePersistenceTracker:
    def __init__(self, config: Optional[PersistenceConfig] = None):
        self.config = config or PersistenceConfig()
        self._records: Dict[Tuple[str, str], EdgeRecord] = {}  # (sport, game_id) -> record
        self._first_price: Dict[Tuple[str, str], float] = {}

    @staticmethod
    def _utcnow() -> datetime:
        return datetime.now(timezone.utc)

    def record_edge(
        self,
        *,
        game_id: str,
        sport: str,
        edge_pct: float,
        price: float,
        now: Optional[datetime] = None,
    ) -> EdgeStatus:
        """Record an observed edge and return its persistence status."""

        if not game_id:
            # Without a stable key, we cannot track persistence.
            return EdgeStatus.APPROVED

        now = now or self._utcnow()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        key = (str(sport).lower(), str(game_id))

        # Fast-track large edges.
        if float(edge_pct) >= float(self.config.fast_track_edge_pct):
            rec = self._records.get(key)
            if rec is None:
                rec = EdgeRecord(
                    game_id=str(game_id),
                    sport=str(sport).lower(),
                    edge_pct=float(edge_pct),
                    first_seen=now,
                    last_seen=now,
                    check_count=1,
                    price_stable=True,
                    alerted=False,
                )
                self._records[key] = rec
                self._first_price[key] = float(price)
            else:
                rec.edge_pct = float(edge_pct)
                rec.last_seen = now
                rec.check_count += 1
            return EdgeStatus.APPROVED if not rec.alerted else EdgeStatus.TRACKING

        rec = self._records.get(key)

        if rec is None:
            self._records[key] = EdgeRecord(
                game_id=str(game_id),
                sport=str(sport).lower(),
                edge_pct=float(edge_pct),
                first_seen=now,
                last_seen=now,
                check_count=1,
                price_stable=True,
                alerted=False,
            )
            self._first_price[key] = float(price)
            return EdgeStatus.TRACKING

        # Update existing record.
        rec.edge_pct = float(edge_pct)
        rec.last_seen = now
        rec.check_count += 1

        # Price stability check vs first seen price.
        first_price = float(self._first_price.get(key, price))
        if abs(float(price) - first_price) > float(self.config.price_stability_threshold):
            rec.price_stable = False
            # Discard and delete.
            self._records.pop(key, None)
            self._first_price.pop(key, None)
            return EdgeStatus.DISCARDED

        # If already alerted, keep tracking but don't re-approve.
        if rec.alerted:
            return EdgeStatus.TRACKING

        # Expire if it took too long.
        age = (now - rec.first_seen).total_seconds()
        if age > float(self.config.max):
            self._records.pop(key, None)
            self._first_price.pop(key, None)
            return EdgeStatus.DISCARDED

        # Approve if it persisted long enough and had enough checks.
        if age >= float(self.config.min_persistence_seconds) and rec.check_count >= int(self.config.min_checks):
            return EdgeStatus.APPROVED

        return EdgeStatus.TRACKING

    def edge_disappeared(self, *, game_id: str, sport: str) -> None:
        key = (str(sport).lower(), str(game_id))
        self._records.pop(key, None)
        self._first_price.pop(key, None)

    def is_approved(self, *, game_id: str, sport: str, now: Optional[datetime] = None) -> bool:
        now = now or self._utcnow()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        key = (str(sport).lower(), str(game_id))
        rec = self._records.get(key)
        if rec is None or rec.alerted or (not rec.price_stable):
            return False
        age = (now - rec.first_seen).total_seconds()
        if age > float(self.config.max):
            return False
        if float(rec.edge_pct) >= float(self.config.fast_track_edge_pct):
            return True
        return age >= float(self.config.min_persistence_seconds) and rec.check_count >= int(self.config.min_checks)

    def get_approved(self, *, now: Optional[datetime] = None) -> List[EdgeRecord]:
        now = now or self._utcnow()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        out: List[EdgeRecord] = []
        for (sport, game_id), rec in list(self._records.items()):
            if self.is_approved(game_id=game_id, sport=sport, now=now):
                out.append(rec)
        return out

    def clear_old_records(self, *, now: Optional[datetime] = None) -> int:
        """Remove records not seen in the last 24 hours."""
        now = now or self._utcnow()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        cutoff = now - timedelta(hours=24)
        removed = 0
        for key, rec in list(self._records.items()):
            if rec.last_seen < cutoff:
                self._records.pop(key, None)
                self._first_price.pop(key, None)
                removed += 1
        return removed

    # Convenience for integration/tests
    def get_record(self, *, game_id: str, sport: str) -> Optional[EdgeRecord]:
        return self._records.get((str(sport).lower(), str(game_id)))


# -------------------------
# Sprint 27 convenience
# -------------------------

_PERSISTENCE_TRACKER: Optional[EdgePersistenceTracker] = None


def get_persistence_tracker(config: Optional[PersistenceConfig] = None) -> EdgePersistenceTracker:
    """Return a process-wide singleton EdgePersistenceTracker.

    UnifiedPipelineV2 uses this so persistence memory survives across
    instantiations in the same process (e.g., tests, interactive runs).
    """

    global _PERSISTENCE_TRACKER
    if _PERSISTENCE_TRACKER is None:
        _PERSISTENCE_TRACKER = EdgePersistenceTracker(config=config)
    return _PERSISTENCE_TRACKER
