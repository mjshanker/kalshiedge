"""regime_tracker.py

Sprint 19: Combined Regime Tracker

Combines:
- Model health (skill vs market) from ModelHealthTracker
- Market regime (sloppiness/tightness) from MarketRegimeTracker

Important constraints:
- This module does NOT adjust the per-game probability. (Anti-gambler's fallacy)
- It produces adjustments to thresholds, sizing, and uncertainty (sigma).

Spec (Part 3):
- combined = 1.0 * skill + 0.6 * slop, clipped to [-5, +5]
- threshold adjustment = -0.01 * score
- sizing multiplier = 1.0 + 0.08 * score, clipped to [0.5, 1.4]
- pause if model broken OR score < -3
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from model_health import ModelHealthTracker
from market_regime import MarketRegimeTracker


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


@dataclass
class CombinedRegimeSignal:
    skill_z: float
    sloppiness_z: float
    combined_score: float


class RegimeTracker:
    def __init__(
        self,
        model_health: Optional[ModelHealthTracker] = None,
        market_regime: Optional[MarketRegimeTracker] = None,
    ):
        self.model_health = model_health or ModelHealthTracker()
        self.market_regime = market_regime or MarketRegimeTracker()

    def get_combined_score(self, sport: Optional[str] = None, bucket: Optional[str] = None) -> float:
        # Choose the most granular available skill score when provided.
        if bucket:
            skill = self.model_health.get_skill_z(scope="bucket", bucket=bucket)
        elif sport:
            skill = self.model_health.get_skill_z(scope="sport", sport=sport)
        else:
            skill = self.model_health.get_skill_z(scope="global")

        slop = self.market_regime.get_sloppiness_z()
        combined = 1.0 * float(skill) + 0.6 * float(slop)
        return float(_clip(combined, -5.0, 5.0))

    def get_signal(self, sport: Optional[str] = None, bucket: Optional[str] = None) -> CombinedRegimeSignal:
        if bucket:
            skill = self.model_health.get_skill_z(scope="bucket", bucket=bucket)
        elif sport:
            skill = self.model_health.get_skill_z(scope="sport", sport=sport)
        else:
            skill = self.model_health.get_skill_z(scope="global")
        slop = self.market_regime.get_sloppiness_z()
        combined = self.get_combined_score(sport=sport, bucket=bucket)
        return CombinedRegimeSignal(skill_z=float(skill), sloppiness_z=float(slop), combined_score=float(combined))

    def get_threshold_adjustment(self, base_threshold: float, sport: Optional[str] = None, bucket: Optional[str] = None) -> float:
        score = self.get_combined_score(sport=sport, bucket=bucket)
        adjustment = -0.01 * score
        return float(base_threshold) + float(adjustment)

    def get_sizing_multiplier(self, sport: Optional[str] = None, bucket: Optional[str] = None) -> float:
        score = self.get_combined_score(sport=sport, bucket=bucket)
        mult = 1.0 + 0.08 * score
        return float(_clip(mult, 0.5, 1.4))

    def should_pause(self, sport: Optional[str] = None, bucket: Optional[str] = None) -> bool:
        if self.model_health.is_model_broken():
            return True
        score = self.get_combined_score(sport=sport, bucket=bucket)
        return score < -3.0
