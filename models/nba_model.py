"""NBA Win Probability Model.

Simple logistic model based on:
- Score differential
- Time remaining
- Home court advantage

Based on published basketball analytics research.
"""

import math


def nba_win_probability(
    score_diff: int,
    seconds_remaining: int,
    home: bool = True,
    has_possession: bool = False,
) -> float:
    """Calculate NBA win probability for home team.
    
    Args:
        score_diff: home_score - away_score (positive = home leading)
        seconds_remaining: total seconds left (48 min regulation = 2880 sec)
        home: True if calculating home team's probability
        has_possession: True if team has the ball (adds ~1 point EV)
    
    Returns:
        Win probability as float between 0.01 and 0.99
    """
    # Handle edge cases
    if seconds_remaining <= 0:
        if score_diff > 0:
            return 0.99
        elif score_diff < 0:
            return 0.01
        else:
            return 0.50
    
    seconds_remaining = max(1, min(seconds_remaining, 3600))
    time_fraction = seconds_remaining / 2880
    
    # Home court advantage: ~2.5 points, decays with time
    home_advantage = 2.5 * time_fraction if home else -2.5 * time_fraction
    
    # Possession worth ~1 point
    possession_value = 1.0 if has_possession else 0.0
    
    # Adjusted differential
    adjusted_diff = score_diff + home_advantage + possession_value
    
    # Std dev of final margin
    # Use smaller base for larger leads (they're more predictive)
    base_std = 11.0
    if abs(score_diff) > 20:
        base_std = 7.5  # Blowouts are more certain
    elif abs(score_diff) > 15:
        base_std = 9.0
    
    std_dev = max(base_std * math.sqrt(time_fraction), 0.3)
    
    # Z-score
    z = adjusted_diff / std_dev
    
    # Logistic transformation
    prob = 1.0 / (1.0 + math.exp(-0.72 * z))
    
    return max(0.01, min(0.99, prob))


def parse_game_clock(quarter: str, time_remaining: str) -> int:
    """Convert game clock to total seconds remaining."""
    try:
        if ":" in time_remaining:
            parts = time_remaining.split(":")
            minutes = int(parts[0])
            seconds = int(parts[1]) if len(parts) > 1 else 0
        else:
            minutes = 0
            seconds = int(float(time_remaining))
    except (ValueError, IndexError):
        minutes = 0
        seconds = 0
    
    time_in_period = minutes * 60 + seconds
    quarter = quarter.upper().strip()
    
    if quarter == "Q1":
        periods_left = 3
    elif quarter == "Q2":
        periods_left = 2
    elif quarter == "Q3":
        periods_left = 1
    elif quarter == "Q4":
        periods_left = 0
    elif quarter.startswith("OT"):
        return time_in_period
    else:
        periods_left = 0
    
    return time_in_period + (periods_left * 12 * 60)
