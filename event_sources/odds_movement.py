"""event_sources/odds_movement.py

Sprint 31 — Sharp odds movement detection.

Detector is feed-driven: the unified pipeline (or any caller) can push ticks
(price/volume). The detector emits EventSignal objects when:
- price moves >5% within a 10 minute window
- volume spikes to >3x recent average

"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Deque, Dict, List, Optional, Tuple

from event_signals import EventSignal, EventType, score_event_impact


def _now_ts() -> float:
    return datetime.now(UTC).timestamp()


@dataclass
class OddsTick:
    ts: float
    price: float
    volume: float


@dataclass
class OddsMovementDetector:
    move_threshold: float = 0.05  # 5% absolute move
    window_seconds: int = 600  # 10 min
    volume_spike_multiple: float = 3.0
    max_history: int = 200

    def __post_init__(self) -> None:
        self._hist: Dict[str, Deque[OddsTick]] = {}

    def ingest_tick(
        self,
        *,
        market_id: str,
        price_yes: float,
        volume: float = 0.0,
        ts: Optional[float] = None,
        sport: str = "",
        team: Optional[str] = None,
    ) -> List[EventSignal]:
        """Ingest a new tick and return any generated signals."""

        market_id = str(market_id)
        ts = float(ts) if ts is not None else _now_ts()
        price_yes = float(price_yes)
        volume = float(volume or 0.0)

        dq = self._hist.setdefault(market_id, collections.deque())
        dq.append(OddsTick(ts=ts, price=price_yes, volume=volume))

        # prune by time
        cutoff = ts - float(self.window_seconds)
        while dq and dq[0].ts < cutoff:
            dq.popleft()

        # bound size
        while len(dq) > int(self.max_history):
            dq.popleft()

        if len(dq) < 2:
            return []

        signals: List[EventSignal] = []

        # --- price movement ---
        oldest = dq[0]
        if oldest.price > 0:
            frac_move = abs(price_yes - oldest.price) / oldest.price
            if frac_move >= float(self.move_threshold):
                score, level = score_event_impact(sport=sport or "default", event_type=EventType.ODDS_MOVEMENT)
                direction = "UP" if price_yes > oldest.price else "DOWN"
                headline = f"Odds movement {direction}: {oldest.price:.3f} → {price_yes:.3f} ({frac_move*100:.1f}%)"
                signals.append(
                    EventSignal(
                        sport=str(sport or ""),
                        event_type=EventType.ODDS_MOVEMENT,
                        impact_level=level,
                        team=team,
                        market_id=market_id,
                        headline=headline,
                        description=headline,
                        source="odds",
                        metadata={
                            "old_price": oldest.price,
                            "new_price": price_yes,
                            "move_frac": frac_move,
                            "window_seconds": self.window_seconds,
                        },
                        impact_score=score,
                    )
                )

        # --- volume spike ---
        vols = [max(0.0, t.volume) for t in dq]
        # Use mean of prior ticks (excluding current) when possible
        if len(vols) >= 3:
            baseline = sum(vols[:-1]) / max(1, (len(vols) - 1))
            if baseline > 0 and volume >= float(self.volume_spike_multiple) * baseline:
                score, level = score_event_impact(sport=sport or "default", event_type=EventType.VOLUME_SPIKE)
                headline = f"Volume spike: {volume:.1f} (baseline {baseline:.1f})"
                signals.append(
                    EventSignal(
                        sport=str(sport or ""),
                        event_type=EventType.VOLUME_SPIKE,
                        impact_level=level,
                        team=team,
                        market_id=market_id,
                        headline=headline,
                        description=headline,
                        source="odds",
                        metadata={
                            "volume": volume,
                            "baseline_volume": baseline,
                            "multiple": (volume / baseline) if baseline else None,
                        },
                        impact_score=score,
                    )
                )

        return signals
