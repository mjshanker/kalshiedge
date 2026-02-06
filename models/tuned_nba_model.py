"""NBA model wrapper that consumes tuned coefficients (Part 6).

We keep the original `nba_win_probability` function intact for compatibility.
This module provides:
- `TunedNBAModel` which pulls champion effective coeffs from CoeffStore
- `nba_win_probability_with_coeffs` which uses provided coeffs

Coefficients used (names match NBA_COEFFICIENTS):
- home_advantage
- home_decay_rate
- variance_scale
- time_curve_exp
- possession_value
"""

from __future__ import annotations

import math
from typing import Dict, Optional

from coeff_store import CoeffStore, NBA_COEFFICIENTS, specs_to_base_coeffs


def nba_win_probability_with_coeffs(
    score_diff: int,
    seconds_remaining: int,
    home: bool,
    has_possession: bool,
    coeffs: Dict[str, float],
) -> float:
    if seconds_remaining <= 0:
        if score_diff > 0:
            return 0.99
        if score_diff < 0:
            return 0.01
        return 0.50

    seconds_remaining = max(1, min(int(seconds_remaining), 3600))
    time_fraction = seconds_remaining / 2880.0

    # Home advantage decays with time remaining
    ha = float(coeffs.get("home_advantage", 2.5))
    hdr = float(coeffs.get("home_decay_rate", 0.02))
    home_points = ha * math.exp(-hdr * (1.0 - time_fraction))
    home_advantage = home_points if home else -home_points

    possession_value = float(coeffs.get("possession_value", 1.0)) if has_possession else 0.0

    adjusted_diff = float(score_diff) + home_advantage + possession_value

    # Std dev scaling
    variance_scale = float(coeffs.get("variance_scale", 1.0))
    time_curve_exp = float(coeffs.get("time_curve_exp", 0.5))

    base_std = 11.0
    if abs(score_diff) > 20:
        base_std = 7.5
    elif abs(score_diff) > 15:
        base_std = 9.0

    std_dev = max(base_std * variance_scale * (max(time_fraction, 1e-6) ** time_curve_exp), 0.3)

    z = adjusted_diff / std_dev
    prob = 1.0 / (1.0 + math.exp(-0.72 * z))

    return max(0.01, min(0.99, prob))


class TunedNBAModel:
    def __init__(self, store: Optional[CoeffStore] = None, model_name: str = "nba_inplay"):
        self.store = store or CoeffStore()
        self.model_name = model_name
        self._base_coeffs = specs_to_base_coeffs(NBA_COEFFICIENTS)

    def get_coeffs(self) -> Dict[str, float]:
        champion = self.store.get_champion(self.model_name)
        return champion.effective_coeffs if champion else dict(self._base_coeffs)

    def win_probability(self, score_diff: int, seconds_remaining: int, home: bool = True, has_possession: bool = False) -> float:
        return nba_win_probability_with_coeffs(
            score_diff=score_diff,
            seconds_remaining=seconds_remaining,
            home=home,
            has_possession=has_possession,
            coeffs=self.get_coeffs(),
        )
