"""External event sources for Sprint 31 event monitoring.

Sources emit :class:`event_signals.EventSignal` objects.
"""

from .injuries import InjuryMonitor
from .odds_movement import OddsMovementDetector

__all__ = ["InjuryMonitor", "OddsMovementDetector"]
