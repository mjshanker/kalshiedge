"""Kalshi fee model.

Kalshi charges a transaction fee based on notional and contract price.
This module implements a simple, Kalshi-specific approximation used by
this repo's edge/confidence calculations.

All prices are in dollars on [0, 1].
"""

from __future__ import annotations

import math


def kalshi_fee_total(price: float, contracts: int, maker: bool = False) -> float:
    """Total fee in dollars for a trade.

    Args:
        price: contract price in dollars (0-1)
        contracts: number of contracts
        maker: if True, use maker fee rate (lower)

    Returns:
        Total fee in dollars rounded up to the nearest cent.
    """
    if contracts <= 0:
        return 0.0
    price = float(price)
    if price <= 0.0 or price >= 1.0:
        # Fees are effectively zero at endpoints for the quadratic model.
        return 0.0

    rate = 0.0175 if maker else 0.07
    raw = rate * contracts * price * (1.0 - price)
    # Guard against float representation error (e.g. 1.75 becoming 1.7500000002).
    raw_cents = (raw - 1e-12) * 100.0
    return math.ceil(raw_cents) / 100.0


def kalshi_fee_per_contract(price: float, contracts: int, maker: bool = False) -> float:
    """Fee per contract for a given order size."""
    denom = max(1, int(contracts))
    return kalshi_fee_total(price, denom, maker) / denom


def net_entry_price(
    price: float,
    contracts: int,
    maker: bool = False,
    slippage: float = 0.0,
) -> float:
    """Effective entry price including fees (and optional slippage)."""
    return float(price) + kalshi_fee_per_contract(price, contracts, maker) + float(slippage)
