"""Configuration for Kalshi Edge detection system."""

# Edge thresholds (minimum edge to trigger alert)
EDGE_THRESHOLD_NBA = 0.08  # 8% minimum edge
EDGE_THRESHOLD_NFL = 0.08  # 8% minimum edge
EDGE_THRESHOLD_SOCCER = 0.08  # 8% minimum edge
EDGE_THRESHOLD_CBB = 0.08  # 8% minimum edge (March Madness)

# Kalshi trading costs
KALSHI_FEE = 0.015  # ~1.5% fee adjustment

# Position sizing (Kelly criterion)
KELLY_FRACTION = 0.25  # Quarter Kelly (conservative)
MAX_POSITION_PCT = 0.05  # Max 5% of bankroll per trade
BANKROLL = 1000  # Starting bankroll for sizing

# Alert settings
ALERT_COOLDOWN_SECONDS = 300  # Don't repeat same alert within 5 min
