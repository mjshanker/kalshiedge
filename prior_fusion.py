"""Sprint 22 — Prior fusion with in-game model.

We keep the in-game model "pure" (live state only) and fuse in ONE scalar
`context.prior_logit` that decays as the game becomes informative.

Spec (Parts 5):

  p_state = base_model.probability(game_state)
  g = decay_factor(game_state)  # 1.0 at start, ~0 at end
  fused_logit = logit(p_state) + g * (context.prior_logit - logit(p_state_start))
  p_fused = expit(fused_logit)
  sigma_fused = sqrt(sigma_state^2 + context.context_sigma^2)

This module implements PriorFusedModel and decay rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple


def logit(p: float) -> float:
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    return math.log(p / (1 - p))


def expit(x: float) -> float:
    if x > 500:
        return 1.0
    if x < -500:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


@dataclass(frozen=True)
class PriorFusedModel:
    """Wrap a base in-game model with context prior fusion.

    base_probability:
      callable(game_state) -> p OR (p, sigma_state)

    p_state_start:
      baseline probability at game start for this sport/model, used as the
      anchor so that applying the prior is a *shift* relative to start.

    sport:
      controls decay behavior.
    """

    base_probability: Callable[[dict], Any]
    sport: str
    p_state_start: float

    def probability(self, game_state: dict, context) -> Tuple[float, float]:
        base_out = self.base_probability(game_state)

        if isinstance(base_out, tuple) and len(base_out) == 2:
            p_state, sigma_state = float(base_out[0]), float(base_out[1])
        else:
            p_state, sigma_state = float(base_out), 0.0

        g = self._decay_factor(game_state)

        fused_logit = logit(p_state) + float(g) * (float(context.prior_logit) - logit(self.p_state_start))
        p_fused = expit(fused_logit)

        sigma_fused = math.sqrt(float(sigma_state) ** 2 + float(getattr(context, "context_sigma", 0.0)) ** 2)
        return float(p_fused), float(sigma_fused)

    def _decay_factor(self, game_state: dict) -> float:
        """1.0 at start, ~0.0 at end."""

        sport = (self.sport or "").lower()

        if sport in ("nba", "cbb"):
            # seconds_remaining / total_seconds
            sec = float(game_state.get("seconds_remaining") or 0.0)
            total = 2880.0 if sport == "nba" else 2400.0
            return max(0.0, min(1.0, sec / total))

        if sport == "nfl":
            sec = float(game_state.get("seconds_remaining") or 0.0)
            return max(0.0, min(1.0, sec / 3600.0))

        if sport == "soccer":
            minute = float(game_state.get("minute") or 0.0)
            return max(0.0, min(1.0, 1.0 - (minute / 90.0)))

        if sport == "tennis":
            sets_played = float(game_state.get("sets_played") or 0.0)
            best_of = float(game_state.get("best_of") or 3.0)
            if best_of <= 0:
                return 0.0
            return max(0.0, min(1.0, 1.0 - (sets_played / best_of)))

        if sport == "ufc":
            round_num = float(game_state.get("round") or 1.0)
            max_rounds = float(game_state.get("max_rounds") or 3.0)
            if max_rounds <= 0:
                return 0.0
            return max(0.0, min(1.0, 1.0 - ((round_num - 1.0) / max_rounds)))

        return 0.0
