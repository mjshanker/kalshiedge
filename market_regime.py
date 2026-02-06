"""market_regime.py

Sprint 19: Market Regime Tracker

Tracks persistent *market regime* (efficient vs sloppy), distinct from model
health. Regime is about participant mix / liquidity / microstructure that can
persist across events.

Spec (Part 2):
- Record snapshots with spread, volume, time-to-close
- Compute sloppiness = z_spread - 0.5 * z_volume
- Provide standardized sloppiness z-score
- Map to regime labels: SLOPPY, SOMEWHAT_SLOPPY, NORMAL, SOMEWHAT_TIGHT, TIGHT

Important:
- This does NOT change the game probability.
- It influences execution/sizing/uncertainty (integration in other modules).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, Optional


@dataclass
class EWMAStats:
    n: int = 0
    mean_ewma: float = 0.0
    # Start with a small variance so z-scores become informative quickly.
    var_ewma: float = 1e-4
    last_update: str = ""

    def update(self, x: float, lam: float) -> None:
        x = float(x)
        lam = float(lam)
        prev_mean = float(self.mean_ewma)
        self.n = int(self.n) + 1
        self.mean_ewma = lam * prev_mean + (1.0 - lam) * x
        dev = x - prev_mean
        self.var_ewma = lam * float(self.var_ewma) + (1.0 - lam) * (dev * dev)
        self.last_update = datetime.now(timezone.utc).isoformat()

    @property
    def std_ewma(self) -> float:
        return math.sqrt(max(1e-12, float(self.var_ewma)))

    def z_of(self, x: float) -> float:
        return (float(x) - float(self.mean_ewma)) / self.std_ewma

    @property
    def z_mean(self) -> float:
        return float(self.mean_ewma) / self.std_ewma


@dataclass
class MarketRegimeStats:
    n_snapshots: int = 0
    spread_stats: EWMAStats = field(default_factory=EWMAStats)
    volume_stats: EWMAStats = field(default_factory=EWMAStats)  # log(volume)
    tau_stats: EWMAStats = field(default_factory=EWMAStats)  # minutes to close
    sloppiness_stats: EWMAStats = field(default_factory=EWMAStats)

    last_sloppiness: float = 0.0

    def to_dict(self) -> dict:
        return {
            "n_snapshots": self.n_snapshots,
            "spread_stats": asdict(self.spread_stats),
            "volume_stats": asdict(self.volume_stats),
            "tau_stats": asdict(self.tau_stats),
            "sloppiness_stats": asdict(self.sloppiness_stats),
            "last_sloppiness": self.last_sloppiness,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "MarketRegimeStats":
        raw = raw or {}
        out = cls()
        out.n_snapshots = int(raw.get("n_snapshots", 0) or 0)
        for k in ["spread_stats", "volume_stats", "tau_stats", "sloppiness_stats"]:
            v = raw.get(k)
            if isinstance(v, dict):
                setattr(out, k, EWMAStats(**v))
        out.last_sloppiness = float(raw.get("last_sloppiness", 0.0) or 0.0)
        return out


class MarketRegimeTracker:
    def __init__(self, path: str = "data/market_regime.json", lam: float = 0.97):
        self.path = path
        self.lam = float(lam)
        self.stats = self._load()

    def _load(self) -> MarketRegimeStats:
        if not self.path or not os.path.exists(self.path):
            return MarketRegimeStats()
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            return MarketRegimeStats.from_dict(raw)
        except Exception:
            return MarketRegimeStats()

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.stats.to_dict(), f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)

    def record_snapshot(self, snapshot: dict) -> float:
        """Record a market microstructure snapshot.

        snapshot should include:
          - spread: float (ask - bid)
          - volume: float
          - seconds_to_close: float (optional)

        Returns:
          sloppiness value (not z) for this snapshot
        """
        snap = snapshot or {}
        spread = float(snap.get("spread", 0.0) or 0.0)
        volume = float(snap.get("volume", 0.0) or 0.0)
        seconds_to_close = float(snap.get("seconds_to_close", snap.get("time_to_close", 0.0)) or 0.0)

        minutes_to_close = max(0.0, seconds_to_close) / 60.0
        log_vol = math.log(max(1.0, volume))

        self.stats.n_snapshots += 1

        # Update baselines
        self.stats.spread_stats.update(spread, lam=self.lam)
        self.stats.volume_stats.update(log_vol, lam=self.lam)
        self.stats.tau_stats.update(minutes_to_close, lam=self.lam)

        # Sloppiness based on standardized components
        z_spread = self.stats.spread_stats.z_of(spread)
        z_vol = self.stats.volume_stats.z_of(log_vol)
        sloppiness = float(z_spread - 0.5 * z_vol)

        self.stats.last_sloppiness = sloppiness
        self.stats.sloppiness_stats.update(sloppiness, lam=self.lam)

        self.save()
        return sloppiness

    def get_sloppiness_z(self) -> float:
        """Positive = sloppy; negative = tight.

        We standardize the *latest* sloppiness observation against the
        EWMA baseline, not the EWMA mean itself. This makes the signal
        responsive for decision-time reporting.
        """
        return float(self.stats.sloppiness_stats.z_of(self.stats.last_sloppiness))

    def get_regime_report(self) -> str:
        z = self.get_sloppiness_z()

        # Cutoffs tuned to be responsive with EWMA baselines.
        if z >= 1.0:
            return "SLOPPY"
        if z >= 0.5:
            return "SOMEWHAT_SLOPPY"
        if z <= -1.0:
            return "TIGHT"
        if z <= -0.5:
            return "SOMEWHAT_TIGHT"
        return "NORMAL"
