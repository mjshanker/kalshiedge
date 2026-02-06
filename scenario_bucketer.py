"""Scenario bucketing for sports game states.

A *bucket* is a coarse label for the game situation used to aggregate
performance statistics (bias/variance/skill) by similar contexts.

Buckets are strings like:
- "nba|late|close"
- "nfl|2min|medium|has_ball"
- "ufc|round_2"

The bucketer is intentionally simple and resilient to missing fields.
"""

from __future__ import annotations

from typing import Any, Dict


def nba_time_bucket(seconds_remaining: int) -> str:
    if seconds_remaining > 36 * 60:
        return "early"
    if seconds_remaining > 18 * 60:
        return "mid"
    if seconds_remaining > 2 * 60:
        return "late"
    return "clutch"


def _margin_bucket(margin: int, *, close: int, medium: int) -> str:
    m = abs(int(margin))
    if m <= close:
        return "close"
    if m <= medium:
        return "medium"
    return "blowout"


def make_bucket(sport: str, game_state: Dict[str, Any]) -> str:
    """Create a bucket key for a given sport and game_state.

    The function supports: nba, nfl, ufc, tennis, soccer, cbb.

    game_state is expected to be a dict. Missing fields default to conservative
    values so bucketing never throws.
    """
    sport_l = (sport or "").lower().strip()
    gs = game_state or {}

    # --- NBA / CBB (basketball) ---
    if sport_l in {"nba", "cbb", "ncaab", "college_basketball"}:
        seconds = int(gs.get("seconds_remaining", gs.get("secs_remaining", 48 * 60)))
        tb = nba_time_bucket(seconds)

        # Try common fields: score_home/score_away, home_score/away_score
        sh = gs.get("score_home", gs.get("home_score", 0))
        sa = gs.get("score_away", gs.get("away_score", 0))
        try:
            margin = int(sh) - int(sa)
        except Exception:
            margin = 0

        mb = _margin_bucket(margin, close=5, medium=12)
        return f"{('nba' if sport_l=='nba' else 'cbb')}|{tb}|{mb}"

    # --- NFL ---
    if sport_l in {"nfl", "football"}:
        seconds = int(gs.get("seconds_remaining", gs.get("secs_remaining", 60 * 60)))
        if seconds > 30 * 60:
            tb = "early"
        elif seconds > 5 * 60:
            tb = "mid"
        elif seconds > 2 * 60:
            tb = "late"
        else:
            tb = "2min"

        sh = gs.get("score_home", gs.get("home_score", 0))
        sa = gs.get("score_away", gs.get("away_score", 0))
        try:
            margin = int(sh) - int(sa)
        except Exception:
            margin = 0
        mb = _margin_bucket(margin, close=7, medium=14)

        has_ball = gs.get("has_ball")
        if has_ball is None:
            # try "possession": "home"/"away" or team id; treat missing as unknown
            poss = (gs.get("possession") or "").lower()
            if poss in {"home", "h"}:
                has_ball = True
            elif poss in {"away", "a"}:
                has_ball = False
            else:
                has_ball = None

        poss_bucket = "has_ball" if has_ball is True else ("no_ball" if has_ball is False else "unknown_ball")
        return f"nfl|{tb}|{mb}|{poss_bucket}"

    # --- UFC / MMA ---
    if sport_l in {"ufc", "mma"}:
        rnd = int(gs.get("round", gs.get("round_num", 1)))
        return f"ufc|round_{max(1, rnd)}"

    # --- Tennis ---
    if sport_l in {"tennis"}:
        set_no = int(gs.get("set", gs.get("set_number", 1)))
        return f"tennis|set_{max(1, set_no)}"

    # --- Soccer ---
    if sport_l in {"soccer", "football_soccer", "epl"}:
        minute = int(gs.get("minute", gs.get("match_minute", 0)))
        if minute < 30:
            tb = "early"
        elif minute < 75:
            tb = "mid"
        else:
            tb = "late"

        sh = gs.get("score_home", gs.get("home_score", 0))
        sa = gs.get("score_away", gs.get("away_score", 0))
        try:
            margin = int(sh) - int(sa)
        except Exception:
            margin = 0

        mb = "close" if abs(margin) <= 1 else "multi"
        return f"soccer|{tb}|{mb}"

    # Fallback
    return f"{sport_l or 'unknown'}|generic"
