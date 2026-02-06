"""Soccer Win Probability Model.

Uses Poisson distribution for modeling remaining goals in a match.
Based on expected goals (xG) rates adjusted for time remaining and red cards.
"""

import math


def poisson_pmf(k: int, lam: float) -> float:
    """Poisson probability mass function.

    P(X = k) = (λ^k * e^(-λ)) / k!

    Args:
        k: Number of events (goals)
        lam: Expected rate (λ)

    Returns:
        Probability of exactly k events
    """
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    if k < 0:
        return 0.0

    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def soccer_win_probability(
    home_score: int,
    away_score: int,
    minute: int,
    home_xg_rate: float = 1.4,  # Expected goals per 90 min (home)
    away_xg_rate: float = 1.1,  # Expected goals per 90 min (away)
    home_red_cards: int = 0,
    away_red_cards: int = 0,
) -> dict:
    """Calculate soccer match outcome probabilities.

    Uses Poisson model for remaining goals based on:
    - Current score
    - Minutes remaining
    - Expected goals rates (with home advantage built in)
    - Red card adjustments

    Args:
        home_score: Current home team goals
        away_score: Current away team goals
        minute: Current match minute (0-90+)
        home_xg_rate: Home team expected goals per 90 min (default 1.4)
        away_xg_rate: Away team expected goals per 90 min (default 1.1)
        home_red_cards: Home team red cards
        away_red_cards: Away team red cards

    Returns:
        dict with:
            - home_win: float (probability home team wins)
            - draw: float (probability of draw)
            - away_win: float (probability away team wins)

    Examples:
        >>> soccer_win_probability(0, 0, 0)
        {"home_win": 0.45, "draw": 0.25, "away_win": 0.30}

        >>> soccer_win_probability(1, 0, 60)
        {"home_win": 0.70, "draw": 0.20, "away_win": 0.10}
    """
    # Calculate remaining minutes (add stoppage time buffer)
    minutes_remaining = max(0, 95 - minute)  # Assume ~5 min stoppage

    # If game is essentially over
    if minutes_remaining <= 2:
        if home_score > away_score:
            return {"home_win": 0.98, "draw": 0.01, "away_win": 0.01}
        elif away_score > home_score:
            return {"home_win": 0.01, "draw": 0.01, "away_win": 0.98}
        else:
            return {"home_win": 0.01, "draw": 0.98, "away_win": 0.01}

    # Adjust xG rates for remaining time
    # Use slightly higher base to account for late game chaos
    time_fraction = minutes_remaining / 90.0

    # Minimum rate floor to prevent overly deterministic results
    min_rate = 0.15

    # Adjust for red cards (~30% reduction per red card)
    home_rate = max(home_xg_rate * time_fraction * (0.70 ** home_red_cards), min_rate)
    away_rate = max(away_xg_rate * time_fraction * (0.70 ** away_red_cards), min_rate)

    # Boost opponent's rate when facing 10 men
    if home_red_cards > away_red_cards:
        away_rate *= 1.15
    elif away_red_cards > home_red_cards:
        home_rate *= 1.15

    # Calculate probability of each outcome
    home_win_prob = 0.0
    draw_prob = 0.0
    away_win_prob = 0.0

    # Sum over possible remaining goals (cap at 6 each for computation)
    max_goals = 7

    for home_goals in range(max_goals):
        p_home = poisson_pmf(home_goals, home_rate)

        for away_goals in range(max_goals):
            p_away = poisson_pmf(away_goals, away_rate)
            p_scoreline = p_home * p_away

            final_home = home_score + home_goals
            final_away = away_score + away_goals

            if final_home > final_away:
                home_win_prob += p_scoreline
            elif final_away > final_home:
                away_win_prob += p_scoreline
            else:
                draw_prob += p_scoreline

    # Normalize to handle truncation error
    total = home_win_prob + draw_prob + away_win_prob
    if total > 0:
        home_win_prob /= total
        draw_prob /= total
        away_win_prob /= total

    return {
        "home_win": round(home_win_prob, 4),
        "draw": round(draw_prob, 4),
        "away_win": round(away_win_prob, 4),
    }


def soccer_match_probability(
    *,
    home_xg: float = 1.4,
    away_xg: float = 1.1,
    minutes_played: int = 0,
    home_score: int = 0,
    away_score: int = 0,
    home_red_cards: int = 0,
    away_red_cards: int = 0,
) -> dict:
    """Back-compat wrapper used by main.py.

    Returns the same 3-way dict as `soccer_win_probability` but with parameter
    names matching the integration spec.
    """
    return soccer_win_probability(
        home_score=home_score,
        away_score=away_score,
        minute=minutes_played,
        home_xg_rate=home_xg,
        away_xg_rate=away_xg,
        home_red_cards=home_red_cards,
        away_red_cards=away_red_cards,
    )


def get_home_win_probability(
    home_score: int,
    away_score: int,
    minute: int,
    home_xg_rate: float = 1.4,
    away_xg_rate: float = 1.1,
    home_red_cards: int = 0,
    away_red_cards: int = 0,
) -> float:
    """Convenience function to get just home win probability."""
    result = soccer_win_probability(
        home_score,
        away_score,
        minute,
        home_xg_rate,
        away_xg_rate,
        home_red_cards,
        away_red_cards,
    )
    return result["home_win"]
