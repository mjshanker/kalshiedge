"""NFL Win Probability Model.

Port of nflfastR spread-adjusted win probability model.
Based on logistic regression with key game state factors.
"""

import math


def nfl_win_probability(
    score_diff: int,
    seconds_remaining: int,
    home: bool,
    spread: float = 0.0,
    down: int = 1,
    distance: int = 10,
    yard_line: int = 50,
    home_timeouts: int = 3,
    away_timeouts: int = 3,
    receive_2h_kick: bool = False,
) -> float:
    """Calculate NFL win probability.
    
    Args:
        score_diff: home_score - away_score (positive = home leading)
        seconds_remaining: total seconds left (3600 = full game)
        home: True if calculating home team's probability
        spread: pre-game spread (negative = home favored, e.g., -7 means home -7)
        down: current down (1-4)
        distance: yards to go for first down
        yard_line: yards from own end zone (25 = own 25, 75 = opp 25, 100 = opp end zone)
        home_timeouts: home team timeouts remaining (0-3)
        away_timeouts: away team timeouts remaining (0-3)
        receive_2h_kick: True if this team receives 2nd half kickoff
    
    Returns:
        Win probability as float between 0.01 and 0.99
    """
    # Handle edge cases
    if seconds_remaining <= 0:
        if score_diff > 0:
            return 0.99 if home else 0.01
        elif score_diff < 0:
            return 0.01 if home else 0.99
        else:
            return 0.50
    
    seconds_remaining = max(1, min(seconds_remaining, 4500))
    time_fraction = seconds_remaining / 3600
    
    # If calculating for away team, flip all perspectives
    if not home:
        score_diff = -score_diff
        spread = -spread
        home_timeouts, away_timeouts = away_timeouts, home_timeouts
        yard_line = 100 - yard_line
        receive_2h_kick = not receive_2h_kick
    
    # === SPREAD ADJUSTMENT ===
    # Spread represents expected margin. -7 means home expected to win by 7.
    # Convert spread to win probability shift.
    # Rule of thumb: each 1 point of spread ≈ 3% win probability
    # Effect diminishes as game progresses
    spread_wp_adj = -spread * 0.03 * time_fraction
    
    # === BASE WIN PROBABILITY FROM SCORE ===
    # Standard deviation of final margin decreases with time
    base_std = 13.0
    std_dev = max(base_std * math.sqrt(time_fraction), 0.5)
    
    # Z-score from score differential
    z = score_diff / std_dev
    
    # Base probability from score
    base_prob = 1.0 / (1.0 + math.exp(-0.55 * z))
    
    # Apply spread adjustment
    prob = base_prob + spread_wp_adj
    
    # === SITUATION ADJUSTMENTS ===
    # Field position matters - being at opponent's goal line is very valuable
    # Expected points: own 20 = ~0.5, midfield = ~2, opp 20 = ~4, opp 2 = ~6
    if yard_line >= 95:
        field_ep = 5.5
    elif yard_line >= 80:
        field_ep = 4.0
    elif yard_line >= 50:
        field_ep = 2.0 + (yard_line - 50) * 0.04
    else:
        field_ep = 0.5 + (yard_line - 20) * 0.05
    
    # Down & distance
    if down == 4:
        if yard_line >= 95 and distance <= 3:
            # 4th & goal, short - about to score or not
            down_adj = 0.0  # Neutral, handled specially below
        else:
            down_adj = -2.0  # Likely giving up ball
    else:
        down_adj = (3 - down) * 0.3 - (distance - 10) * 0.03
    
    # Situation adjustment to probability (small weight)
    situation_wp_adj = (field_ep + down_adj) * 0.008 * time_fraction
    prob += situation_wp_adj
    
    # === SPECIAL CASE: 4th & Goal, must score ===
    if down == 4 and yard_line >= 95 and seconds_remaining <= 30:
        # If down by 1-7 points with ball at goal line, chance is about TD probability
        # TD success from 2-yard line: ~50-55%
        # But also need to be within 1 score
        if -8 < score_diff <= 0:
            # Roughly 50% chance to score TD, ties or wins the game
            td_prob = 0.50 if distance <= 3 else 0.35
            if score_diff >= -6:
                # TD wins outright
                prob = td_prob * 0.95  # TD likely wins
            else:
                # TD ties, need OT
                prob = td_prob * 0.50  # TD ties, 50% OT
    
    # === 2ND HALF KICKOFF ===
    if seconds_remaining > 1800 and receive_2h_kick:
        prob += 0.015 * (seconds_remaining - 1800) / 1800
    
    # === TIMEOUT VALUE ===
    if seconds_remaining < 180:
        timeout_diff = home_timeouts - away_timeouts
        time_urgency = (180 - seconds_remaining) / 180
        prob += timeout_diff * 0.02 * time_urgency
    
    # Clamp final probability
    return max(0.01, min(0.99, prob))


def parse_nfl_game_clock(quarter: str, time_remaining: str) -> int:
    """Convert NFL game clock to total seconds remaining."""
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
    
    return time_in_period + (periods_left * 15 * 60)
