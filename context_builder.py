"""Sprint 22 — Context/Prior Builder.

Builds pregame context from carryover factors (rest, injuries, travel) and
outputs ONE scalar prior_logit (plus sigma + flags).

CRITICAL CONSTRAINT
-------------------
Do NOT pass a large vector of carryover features into the in-game model.
Instead produce ONE scalar prior_logit that decays as the game becomes
informative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

from injury_tracker import InjuryTracker
from rest_tracker import RestTracker


def logit(p: float) -> float:
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    return math.log(p / (1 - p))


@dataclass(frozen=True)
class Context:
    prior_logit: float  # Pregame belief
    context_sigma: float  # Uncertainty from info quality
    flags: tuple[str, ...]  # Diagnostic tags

    # Breakdown for logging
    base_prior_logit: float
    rest_adjustment: float
    injury_adjustment: float
    travel_adjustment: float


@dataclass(frozen=True)
class TeamContext:
    team_id: str
    team_name: str
    days_rest: int
    is_back_to_back: bool
    travel_miles: float
    timezone_shift: int
    injuries: list[dict]
    confirmed_out: list[str]
    questionable: list[str]


class ContextBuilder:
    """Build pregame Context from carryover factors."""

    NBA_REST_COEFFICIENTS = {0: -2.25, 1: -1.09, 2: -0.58, 3: 0.0}

    TRAVEL_POINTS_PER_1000_MILES = 3.0
    EASTWARD_JETLAG_POINTS_PER_HOUR = 1.3

    # 1 point of margin ≈ 0.035 in logit space (rule-of-thumb)
    POINTS_TO_LOGIT = 0.035

    def __init__(self):
        self.rest_tracker = RestTracker()
        self.injury_tracker = InjuryTracker()

    async def build(self, event: dict, sport: str, asof_ts: datetime | None = None) -> Context:
        """Build Context for an event.

        Expected event keys (best-effort):
          - home_team_id, away_team_id
          - home_team, away_team (names)
          - game_date (ISO) or date-ish
          - external_odds (optional implied home win prob)
        """

        sport = (sport or "").lower()
        asof_ts = asof_ts or datetime.now(UTC)
        game_date = event.get("game_date") or event.get("date") or asof_ts

        # 1) Base prior from external odds or neutral
        base_prior_logit = self._base_prior(event, sport=sport)

        # 2) Rest info for both teams
        home_id = str(event.get("home_team_id") or "")
        away_id = str(event.get("away_team_id") or "")

        home_rest = (
            await self.rest_tracker.get_team_rest(home_id, game_date, sport)
            if home_id
            else {"days_rest": 3, "is_back_to_back": False, "games_in_last_7_days": 0, "travel_miles": 0.0, "timezone_shift": 0}
        )
        away_rest = (
            await self.rest_tracker.get_team_rest(away_id, game_date, sport)
            if away_id
            else {"days_rest": 3, "is_back_to_back": False, "games_in_last_7_days": 0, "travel_miles": 0.0, "timezone_shift": 0}
        )

        # 3) Injury info for both teams
        home_inj = await self.injury_tracker.get_injury_impact(home_id, sport) if home_id else {
            "total_points_out": 0.0,
            "uncertainty_points": 0.0,
            "confirmed_out": [],
            "questionable": [],
        }
        away_inj = await self.injury_tracker.get_injury_impact(away_id, sport) if away_id else {
            "total_points_out": 0.0,
            "uncertainty_points": 0.0,
            "confirmed_out": [],
            "questionable": [],
        }

        # 4) Calculate adjustments (home perspective)
        rest_adj_pts = self._rest_adjustment_points(home_rest, away_rest, sport=sport)
        injury_adj_pts = self._injury_adjustment_points(home_inj, away_inj)
        travel_adj_pts = self._travel_adjustment_points(home_rest, away_rest, sport=sport)

        total_adj_pts = rest_adj_pts + injury_adj_pts + travel_adj_pts

        # 5) prior_logit
        prior_logit = float(base_prior_logit) + float(total_adj_pts) * self.POINTS_TO_LOGIT

        # 6) context_sigma (uncertainty)
        context_sigma = self._context_sigma(home_inj, away_inj, home_rest, away_rest)

        # 7) flags
        flags = tuple(self._flags(home_rest, away_rest, home_inj, away_inj))

        return Context(
            prior_logit=float(prior_logit),
            context_sigma=float(context_sigma),
            flags=flags,
            base_prior_logit=float(base_prior_logit),
            rest_adjustment=float(rest_adj_pts),
            injury_adjustment=float(injury_adj_pts),
            travel_adjustment=float(travel_adj_pts),
        )

    def _base_prior(self, event: dict, sport: str) -> float:
        # If caller provides an implied home win prob, use it.
        p = event.get("external_odds")
        if p is not None:
            try:
                return logit(float(p))
            except Exception:
                pass

        # Neutral fallback: mild home edge. (NBA ~55% at tip on average)
        if sport in ("nba", "cbb"):
            return logit(0.55)
        if sport == "nfl":
            return logit(0.54)
        return logit(0.50)

    def _rest_adjustment_points(self, home_rest: dict, away_rest: dict, sport: str) -> float:
        if sport not in ("nba", "cbb"):
            return 0.0

        coeffs = self.NBA_REST_COEFFICIENTS
        home_days = min(int(home_rest.get("days_rest", 3)), 3)
        away_days = min(int(away_rest.get("days_rest", 3)), 3)

        home_penalty = float(coeffs.get(home_days, 0.0))
        away_penalty = float(coeffs.get(away_days, 0.0))

        # Home perspective: home penalty minus away penalty.
        # Example: home B2B (-2.25) vs away rested (0) => -2.25.
        return home_penalty - away_penalty

    def _injury_adjustment_points(self, home_inj: dict, away_inj: dict) -> float:
        # Home loses from its outs; gains from opponent outs.
        home_out = float(home_inj.get("total_points_out") or 0.0)
        away_out = float(away_inj.get("total_points_out") or 0.0)
        return -home_out + away_out

    def _travel_adjustment_points(self, home_rest: dict, away_rest: dict, sport: str) -> float:
        if sport not in ("nba", "cbb"):
            return 0.0

        # Penalize teams for travel miles (mostly relevant in B2B / tight spots).
        # Convert to home perspective: opponent travel helps home, home travel hurts.
        home_miles = float(home_rest.get("travel_miles") or 0.0)
        away_miles = float(away_rest.get("travel_miles") or 0.0)

        miles_pts = (away_miles - home_miles) / 1000.0 * self.TRAVEL_POINTS_PER_1000_MILES

        # Jetlag: only eastward matters (positive tz shift = eastward).
        # Our RestTracker returns signed hours shift (new_tz - old_tz).
        home_tz = int(home_rest.get("timezone_shift") or 0)
        away_tz = int(away_rest.get("timezone_shift") or 0)

        jetlag_pts = 0.0
        if away_tz > 0:
            jetlag_pts += float(away_tz) * self.EASTWARD_JETLAG_POINTS_PER_HOUR
        if home_tz > 0:
            jetlag_pts -= float(home_tz) * self.EASTWARD_JETLAG_POINTS_PER_HOUR

        return float(miles_pts + jetlag_pts)

    def _context_sigma(self, home_inj: dict, away_inj: dict, home_rest: dict, away_rest: dict) -> float:
        # Sigma is in probability-space terms; keep small.
        sigma = 0.0

        # Injuries: questionable adds uncertainty.
        unc = float(home_inj.get("uncertainty_points") or 0.0) + float(away_inj.get("uncertainty_points") or 0.0)
        if unc >= 6.0:
            sigma += 0.04
        elif unc >= 2.0:
            sigma += 0.02
        elif unc > 0.0:
            sigma += 0.01

        # Heavy schedule adds some uncertainty.
        if int(home_rest.get("games_in_last_7_days") or 0) >= 4 or int(away_rest.get("games_in_last_7_days") or 0) >= 4:
            sigma += 0.01

        return float(sigma)

    def _flags(self, home_rest: dict, away_rest: dict, home_inj: dict, away_inj: dict) -> list[str]:
        flags: list[str] = []

        if home_rest.get("is_back_to_back"):
            flags.append("home_b2b")
        if away_rest.get("is_back_to_back"):
            flags.append("away_b2b")

        if home_rest.get("is_back_to_back") and int(away_rest.get("days_rest") or 0) >= 3:
            flags.append("home_b2b_vs_rested")
        if away_rest.get("is_back_to_back") and int(home_rest.get("days_rest") or 0) >= 3:
            flags.append("away_b2b_vs_rested")

        if home_inj.get("confirmed_out"):
            flags.append("home_major_absence")
        if away_inj.get("confirmed_out"):
            flags.append("away_major_absence")

        if (home_inj.get("questionable") or []) or (away_inj.get("questionable") or []):
            flags.append("key_status_uncertain")

        return flags
