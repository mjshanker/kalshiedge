"""College basketball probability model.

Core idea:
- Use an efficiency margin rating (AdjEM) to estimate expected margin.
- Scale by tempo (possessions).
- Map to win probability via logistic.

This is intentionally lightweight for edge detection (not a full sim).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class CBBTeamRatings:
    team: str
    adj_em: float
    adj_o: Optional[float] = None
    adj_d: Optional[float] = None
    adj_t: float = 67.5


def cbb_win_probability(
    team_a: CBBTeamRatings,
    team_b: CBBTeamRatings,
    neutral_site: bool = True,
    team_a_home: bool = False,
) -> float:
    """Pregame win probability for team_a."""

    eff_diff = float(team_a.adj_em) - float(team_b.adj_em)
    if not neutral_site:
        eff_diff += 3.5 if team_a_home else -3.5

    avg_tempo = (float(team_a.adj_t) + float(team_b.adj_t)) / 2.0
    tempo_factor = avg_tempo / 67.5
    expected_possessions = 70.0 * tempo_factor
    expected_margin = eff_diff * (expected_possessions / 100.0)

    std_dev = 11.0
    z = expected_margin / std_dev
    # Calibrated logistic slope so typical March Madness mismatches (e.g. elite vs average)
    # land closer to observed market ranges.
    prob = 1.0 / (1.0 + math.exp(-1.3 * z))
    return max(0.01, min(0.99, float(prob)))


def cbb_live_win_probability(
    team_a: CBBTeamRatings,
    team_b: CBBTeamRatings,
    team_a_score: int,
    team_b_score: int,
    seconds_remaining: int,
    team_a_possession: bool = False,
) -> float:
    """In-game win probability for team_a.

    Blends pregame model with score/time-based estimate.
    Based on prompt spec.
    """

    pregame_prob = cbb_win_probability(team_a, team_b, neutral_site=True)

    score_diff = int(team_a_score) - int(team_b_score)
    if team_a_possession:
        score_diff += 1

    minutes_remaining = max(0.0, float(seconds_remaining) / 60.0)
    time_weight = 1.0 - (minutes_remaining / 40.0)  # 0 at start, 1 at end
    time_weight = max(0.0, min(1.0, time_weight))

    # Increase variance early; shrink late.
    std_dev = 11.0 * math.sqrt(max(0.001, minutes_remaining / 40.0))
    z = score_diff / std_dev
    score_prob = 1.0 / (1.0 + math.exp(-1.3 * z))

    blended = (1.0 - time_weight) * pregame_prob + time_weight * score_prob
    return max(0.01, min(0.99, float(blended)))
