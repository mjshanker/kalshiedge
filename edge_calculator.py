"""Edge calculation and position sizing for Kalshi trading."""

from __future__ import annotations

from config import KALSHI_FEE, KELLY_FRACTION, MAX_POSITION_PCT, BANKROLL


def calculate_edge(
    model_prob: float,
    kalshi_ask: float,
    kalshi_bid: float,
    fee: float = KALSHI_FEE,
) -> dict:
    """Calculate trading edge between model probability and market prices.

    Args:
        model_prob: Our model's probability (0-1)
        kalshi_ask: Price to buy YES (0-1)
        kalshi_bid: Price to sell YES (0-1)
        fee: Kalshi fee adjustment (default ~1.5%)

    Returns:
        dict with:
            - edge: float (positive = buy YES, negative = buy NO)
            - edge_pct: float (edge as percentage)
            - action: str ("BUY_YES", "BUY_NO", or "NO_TRADE")
            - entry_price: float (price we'd pay, or None)
            - expected_value: float (EV per dollar risked)
    """
    # Edge for buying YES
    yes_edge = model_prob - kalshi_ask - fee

    # Edge for buying NO
    no_edge = (1 - model_prob) - (1 - kalshi_bid) - fee

    MIN_EDGE = 0.02  # 2% minimum edge

    if yes_edge > no_edge and yes_edge > MIN_EDGE:
        entry_price = kalshi_ask
        ev = (model_prob * (1 - entry_price) - (1 - model_prob) * entry_price) / entry_price
        return {
            "edge": yes_edge,
            "edge_pct": yes_edge * 100,
            "action": "BUY_YES",
            "entry_price": entry_price,
            "expected_value": ev,
        }
    elif no_edge > MIN_EDGE:
        entry_price = 1 - kalshi_bid
        ev = ((1 - model_prob) * kalshi_bid - model_prob * (1 - kalshi_bid)) / entry_price
        return {
            "edge": no_edge,
            "edge_pct": no_edge * 100,
            "action": "BUY_NO",
            "entry_price": entry_price,
            "expected_value": ev,
        }
    else:
        return {
            "edge": max(yes_edge, no_edge),
            "edge_pct": max(yes_edge, no_edge) * 100,
            "action": "NO_TRADE",
            "entry_price": None,
            "expected_value": 0,
        }


def calculate_three_way_edge(model_probs: dict, kalshi_prices: dict, fee: float = KALSHI_FEE) -> dict:
    """Calculate best edge for a 3-way market (home/draw/away).

    Expected:
      model_probs: {"home_win": p, "draw": p, "away_win": p}

    kalshi_prices can be either:
      - flat keys: home_win_ask, home_win_bid, draw_ask, draw_bid, away_win_ask, away_win_bid
      - or nested: {"home_win": {"ask":..., "bid":...}, ...}

    Returns a dict similar to calculate_edge but with:
      - action: BUY_HOME_WIN / BUY_DRAW / BUY_AWAY_WIN / NO_TRADE
      - selection: one of home_win/draw/away_win
    """

    def _get_ask_bid(sel: str) -> tuple[float | None, float | None]:
        if isinstance(kalshi_prices.get(sel), dict):
            d = kalshi_prices.get(sel) or {}
            return d.get("ask"), d.get("bid")
        ask = kalshi_prices.get(f"{sel}_ask")
        bid = kalshi_prices.get(f"{sel}_bid")
        # also support "draw_ask" naming
        if sel == "draw":
            ask = kalshi_prices.get("draw_ask", ask)
            bid = kalshi_prices.get("draw_bid", bid)
        return ask, bid

    best = {
        "edge": -1e9,
        "edge_pct": -1e9,
        "action": "NO_TRADE",
        "entry_price": None,
        "expected_value": 0,
        "selection": None,
    }

    for sel, action_name in (("home_win", "BUY_HOME_WIN"), ("draw", "BUY_DRAW"), ("away_win", "BUY_AWAY_WIN")):
        p = float(model_probs.get(sel, 0.0) or 0.0)
        ask, bid = _get_ask_bid(sel)
        if ask is None or bid is None:
            continue
        try:
            ask_f = float(ask)
            bid_f = float(bid)
        except Exception:
            continue
        if ask_f <= 0 or bid_f <= 0:
            continue

        r = calculate_edge(p, ask_f, bid_f, fee=fee)
        if r["action"] == "BUY_YES" and r["edge"] > best["edge"]:
            best = {
                **r,
                "action": action_name,
                "selection": sel,
            }

    if best["selection"] is None:
        return {
            "edge": 0.0,
            "edge_pct": 0.0,
            "action": "NO_TRADE",
            "entry_price": None,
            "expected_value": 0,
            "selection": None,
        }

    return best


def calculate_position_size(
    edge: float,
    entry_price: float,
    bankroll: float = BANKROLL,
    kelly_fraction: float = KELLY_FRACTION,
    max_pct: float = MAX_POSITION_PCT,
) -> dict:
    """Calculate position size using Kelly criterion."""
    if edge <= 0 or entry_price <= 0 or entry_price >= 1:
        return {"contracts": 0, "dollars": 0.0, "pct_bankroll": 0.0}

    kelly_pct = edge / (1 - entry_price)
    position_pct = kelly_pct * kelly_fraction
    position_pct = min(position_pct, max_pct)

    dollars = bankroll * position_pct
    contracts = int(dollars / entry_price)

    actual_dollars = contracts * entry_price
    actual_pct = (actual_dollars / bankroll) * 100 if bankroll > 0 else 0

    return {
        "contracts": contracts,
        "dollars": round(actual_dollars, 2),
        "pct_bankroll": round(actual_pct, 1),
    }


def format_edge_summary(
    sport: str,
    matchup: str,
    game_state: str,
    model_prob: float,
    market_price: float,
    edge_result: dict,
    position: dict,
) -> str:
    """Format edge detection as readable summary."""

    edge_pct = edge_result.get("edge_pct", 0)

    return (
        f"{sport.upper()} | {matchup} | {game_state}\n"
        f"Model: {model_prob*100:.1f}% | Market: {market_price*100:.1f}%\n"
        f"Edge: {edge_pct:+.1f}% | Action: {edge_result.get('action')}\n"
        f"Position: {position.get('contracts', 0)} contracts (${position.get('dollars', 0)})"
    )
